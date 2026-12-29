import asyncio
import math
import queue
import threading
import time
from fractions import Fraction
import cv2
import numpy as np
from avatars import create_avatar
from utils.audio import sanitize_pcm16_for_webrtc, trim_silence_pcm
from utils.logger import get_logger

logger = get_logger("StreamWebRTC")

try:
    from av import VideoFrame, AudioFrame
    from aiortc import VideoStreamTrack, MediaStreamTrack
    HAS_WEBRTC_MEDIA = True
except Exception as exc:
    logger.error(f"Không nạp được aiortc/av: {exc}")
    HAS_WEBRTC_MEDIA = False
    VideoFrame = AudioFrame = None

    class VideoStreamTrack:  # type: ignore
        kind = "video"
        def stop(self):
            pass

    class MediaStreamTrack:  # type: ignore
        kind = "audio"
        def stop(self):
            pass


FADE_OUT_ALPHAS = (0.80, 0.60, 0.40, 0.20)


def _prepare_frame(frame: np.ndarray, max_dim: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    longest = max(w, h)
    if longest > max_dim:
        scale = max_dim / float(longest)
        w = int(w * scale)
        h = int(h * scale)
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    if (frame.shape[1], frame.shape[0]) != (w, h):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame)


class AvatarAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, video_fps: int = 25):
        super().__init__()
        self.sample_rate = 48000
        self.samples_per_frame = 960  # 20ms @ 48kHz (chuẩn Opus WebRTC)
        self.video_fps = max(1, int(video_fps))
        self.samples_per_video_frame = max(1, int(round(self.sample_rate / float(self.video_fps))))  # 1920 @ 25fps
        self.queue = asyncio.Queue()
        self._utt_audio_queue: queue.Queue = queue.Queue()
        self._utt_audio_lock = threading.Lock()
        self._active_utt_id: int = -1
        self._active_utt_start_pts: int = 0
        self._active_utt_total_samples: int = 0
        self._utt_emitted_packets: int = 0
        self._utt_underruns: int = 0
        self._video_track = None
        self.recent_48k = np.zeros(19200, dtype=np.int16)
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)
        self._pts = 0
        self._master_start: float | None = None
        self._emitted_pts: int = 0
        self._emitted_wall_ts: float = 0.0
        self._last_paired_pts_sec: float | None = None
        self._last_audio_pts_sec: float = 0.0
        self._last_pair_offset_ms: float = 0.0
        self._speech_pcm: np.ndarray = np.zeros(0, dtype=np.int16)
        self._speech_start_pts: int = 0
        self._speech_end_pts: int = 0
        self._silent_frames_count: int = 0
        self.webrtc_active = False
        self._last_recv_ts = 0.0
        self._clock_pcm: np.ndarray | None = None
        self._clock_started_at: float = 0.0
        self._clock_offset_sec: float = 0.0
        self._clock_rate: float = 1.0
        self._clock_playing: bool = False

    def attach_video_track(self, video_track):
        """Liên kết AudioTrack <-> VideoTrack để mở cổng phát âm thanh đúng lúc pre-buffer video sẵn sàng."""
        self._video_track = video_track

    def _drain_utt_audio(self):
        while True:
            try:
                self._utt_audio_queue.get_nowait()
            except queue.Empty:
                break

    def begin_continuous_utterance(self, utt_id: int, pcm_48k: np.ndarray):
        """Đẩy NGUYÊN TỬ toàn bộ các gói 20ms (960 mẫu mono int16 @ 48kHz) của câu nói vào hàng đợi
        ngay khi bộ đệm trước (pre-buffer) của VideoTrack đã sẵn sàng -> đảm bảo audio liền mạch 100%,
        không bao giờ chèn gói 0-im lặng giữa câu gây tiếng giật/rè."""
        arr = np.asarray(pcm_48k, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return
        rem = arr.size % self.samples_per_frame
        if rem:
            arr = np.pad(arr, (0, self.samples_per_frame - rem))

        packets = []
        for i in range(0, arr.size, self.samples_per_frame):
            packets.append(np.ascontiguousarray(arr[i : i + self.samples_per_frame], dtype=np.int16))

        with self._utt_audio_lock:
            self._drain_utt_audio()
            self._active_utt_id = int(utt_id)
            self._active_utt_start_pts = self._pts
            self._active_utt_total_samples = arr.size
            self._utt_emitted_packets = 0
            self._utt_underruns = 0
            for pkt in packets:
                self._utt_audio_queue.put_nowait((int(utt_id), pkt))

    def get_utterance_playback_state(self, utt_id: int) -> tuple[bool, int, bool]:
        """Trả về (started, played_samples, finished) theo đồng hồ mẫu thực tế của AudioTrack."""
        with self._utt_audio_lock:
            if self._active_utt_id != int(utt_id):
                return False, 0, False
            start_pts = self._active_utt_start_pts
            total = self._active_utt_total_samples
        played = max(0, self.current_play_sample() - start_pts)
        finished = played >= total
        return True, played, finished

    def get_audio_stats(self) -> dict:
        with self._utt_audio_lock:
            return {
                "active_utt_id": self._active_utt_id,
                "emitted_packets": self._utt_emitted_packets,
                "underruns": self._utt_underruns,
                "queued_packets": self._utt_audio_queue.qsize(),
            }

    def get_master_start(self) -> float:
        """Đồng hồ monotonic chung giữa AvatarAudioTrack và AvatarVideoTrack."""
        if self._master_start is None:
            self._master_start = time.perf_counter()
        return self._master_start

    def current_play_sample(self) -> int:
        if self._emitted_wall_ts > 0.0:
            elapsed = max(0.0, min(0.06, time.perf_counter() - self._emitted_wall_ts))
            return self._emitted_pts + int(elapsed * self.sample_rate)
        return self._pts

    def _push_recent(self, chunk: np.ndarray):
        n = len(chunk)
        if n >= len(self.recent_48k):
            self.recent_48k = chunk[-len(self.recent_48k):].copy()
        else:
            self.recent_48k = np.concatenate([self.recent_48k[n:], chunk])

    def put_pcm(self, pcm_int16: np.ndarray, trim_silence: bool = True):
        """Nhận mảng PCM 48kHz gốc, cắt lặng + làm sạch headroom 0.88 + fade 5ms + đệm tròn bội số 1920 mẫu (40ms @ 25 FPS).
        Ở chế độ liên kết WebRTC, giao thẳng sang worker batch/pre-buffer của VideoTrack."""
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return
        if trim_silence:
            trimmed = trim_silence_pcm(arr, sample_rate=self.sample_rate, threshold_db=-38.0, pad_ms=40)
            if trimmed.size > 0:
                arr = trimmed
        arr = sanitize_pcm16_for_webrtc(arr, sample_rate=self.sample_rate, target_peak=0.88, fade_ms=5.0)

        rem = arr.size % self.samples_per_video_frame
        if rem:
            arr = np.pad(arr, (0, self.samples_per_video_frame - rem))

        self._speech_pcm = arr.copy()
        self._speech_start_pts = self._pts
        self._speech_end_pts = self._pts + arr.size
        self._silent_frames_count = 0

        if self._video_track is not None:
            pcm_16k = arr.reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0
            self._video_track.start_utterance_render(arr, pcm_16k)
            return

        for i in range(0, arr.size, self.samples_per_frame):
            chunk = arr[i : i + self.samples_per_frame]
            if chunk.size < self.samples_per_frame:
                chunk = np.pad(chunk, (0, self.samples_per_frame - chunk.size))
            self.queue.put_nowait(chunk)

    def start_clock_playback(self, pcm_int16: np.ndarray, offset_sec: float = 0.0, playback_rate: float = 1.0):
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        self._clock_pcm = arr
        self._clock_offset_sec = max(0.0, float(offset_sec))
        self._clock_rate = max(0.25, min(3.0, float(playback_rate or 1.0)))
        self._clock_started_at = time.perf_counter()
        self._clock_playing = arr.size > 0

    def sync_clock(self, offset_sec: float, playback_rate: float = 1.0):
        if not self._clock_playing or self._clock_pcm is None:
            return
        now = time.perf_counter()
        self._clock_rate = max(0.25, min(3.0, float(playback_rate or 1.0)))
        predicted = self._clock_offset_sec + (now - self._clock_started_at) * self._clock_rate
        if abs(predicted - float(offset_sec)) > 0.035:
            self._clock_offset_sec = max(0.0, float(offset_sec))
            self._clock_started_at = now

    def stop_clock_playback(self):
        self._clock_playing = False

    @property
    def is_clock_playing(self) -> bool:
        if not self._clock_playing or self._clock_pcm is None:
            return False
        cur_sec = self._clock_offset_sec + (time.perf_counter() - self._clock_started_at) * self._clock_rate
        dur_sec = self._clock_pcm.size / float(self.sample_rate)
        if cur_sec >= dur_sec + 0.08:
            self._clock_playing = False
            return False
        return True

    def get_clock_window(self) -> tuple[np.ndarray | None, bool]:
        if not self.is_clock_playing or self._clock_pcm is None:
            return None, False
        cur_sec = self._clock_offset_sec + (time.perf_counter() - self._clock_started_at) * self._clock_rate
        pcm = self._clock_pcm
        n = pcm.size
        rel = int(cur_sec * self.sample_rate)
        if rel < -960 or rel >= n:
            return None, False
        start_idx = rel - 14400
        end_idx = rel + 4800
        out = np.zeros(19200, dtype=np.int16)
        src_start = max(0, start_idx)
        src_end = min(n, end_idx)
        if src_end > src_start:
            dst_start = src_start - start_idx
            dst_end = dst_start + (src_end - src_start)
            out[dst_start:dst_end] = pcm[src_start:src_end]
        return out, True

    def get_window_for_video(
        self,
        consume: bool = False,
        n_chunks: int = 2,
        target_sample: int | None = None,
    ) -> tuple[np.ndarray | None, bool]:
        if self._clock_pcm is not None and self.is_clock_playing:
            return self.get_clock_window()
        if consume and (time.time() - getattr(self, "_last_recv_ts", 0.0) > 0.5):
            steps = max(1, min(int(n_chunks), 8))
            for _ in range(steps):
                try:
                    c = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    c = np.zeros(self.samples_per_frame, dtype=np.int16)
                self.latest_chunk = c
                self._push_recent(c)
                self._pts += self.samples_per_frame
            play_sample = self._pts
        elif target_sample is not None:
            play_sample = int(target_sample)
        else:
            play_sample = self.current_play_sample()
        if (
            self._speech_pcm.size == 0
            or play_sample < self._speech_start_pts - 960
            or play_sample >= self._speech_end_pts
        ):
            self._silent_frames_count = 0
            return None, False
        pcm = self._speech_pcm
        n = pcm.size
        rel = play_sample - self._speech_start_pts
        start_idx = rel - 14400
        end_idx = rel + 4800
        out = np.zeros(19200, dtype=np.int16)
        src_start = max(0, start_idx)
        src_end = min(n, end_idx)
        if src_end > src_start:
            dst_start = src_start - start_idx
            dst_end = dst_start + (src_end - src_start)
            out[dst_start:dst_end] = pcm[src_start:src_end]
        return out, True

    def clear(self):
        """Xóa sạch buffer câu cũ; thêm ramp tắt mượt 5ms nếu đang phát dở để không gây tiếng bụp."""
        self._clock_playing = False
        self._clock_pcm = None
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        with self._utt_audio_lock:
            was_playing = not self._utt_audio_queue.empty()
            self._drain_utt_audio()
            if was_playing and self.latest_chunk.size == self.samples_per_frame:
                last_val = float(self.latest_chunk[-1])
                if abs(last_val) > 32.0:
                    tail = np.zeros(self.samples_per_frame, dtype=np.int16)
                    ramp_n = min(240, self.samples_per_frame)
                    ramp = np.linspace(1.0, 0.0, ramp_n, dtype=np.float32)
                    tail[:ramp_n] = np.clip(np.round(last_val * ramp), -32767.0, 32767.0).astype(np.int16)
                    self._utt_audio_queue.put_nowait((-1, tail))
            self._active_utt_id = -1
            self._active_utt_total_samples = 0

        if self._video_track is not None and hasattr(self._video_track, "clear_utterance"):
            self._video_track.clear_utterance()
        self._speech_pcm = np.zeros(0, dtype=np.int16)
        self._speech_start_pts = self._pts
        self._speech_end_pts = self._pts
        self._silent_frames_count = 0
        self._last_paired_pts_sec = None
        self.recent_48k[:] = 0
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)

    async def recv(self):
        self.webrtc_active = True
        self._last_recv_ts = time.time()
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(0.02)
            return None
        master_start = self.get_master_start()
        wait = master_start + (self._pts / float(self.sample_rate)) - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        elif wait < -0.2:
            self._master_start = time.perf_counter() - (self._pts / float(self.sample_rate))

        chunk = None
        in_utt = False
        with self._utt_audio_lock:
            try:
                pkt_utt, chunk = self._utt_audio_queue.get_nowait()
                if pkt_utt == self._active_utt_id and self._active_utt_id >= 0:
                    self._utt_emitted_packets += 1
                    in_utt = True
            except queue.Empty:
                if (
                    self._active_utt_id >= 0
                    and self._pts >= self._active_utt_start_pts
                    and self._pts < self._active_utt_start_pts + self._active_utt_total_samples
                ):
                    self._utt_underruns += 1

        if chunk is None:
            try:
                chunk = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                chunk = np.zeros(self.samples_per_frame, dtype=np.int16)

        audio_pts_sec = self._pts / float(self.sample_rate)
        self._last_audio_pts_sec = audio_pts_sec
        self._last_paired_pts_sec = audio_pts_sec if in_utt else None

        self.latest_chunk = chunk
        self._push_recent(chunk)
        self._emitted_pts = self._pts
        self._emitted_wall_ts = time.perf_counter()
        frame = AudioFrame.from_ndarray(
            np.ascontiguousarray(chunk, dtype=np.int16).reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
        frame.time_base = Fraction(1, self.sample_rate)
        self._pts += self.samples_per_frame
        return frame


class AvatarVideoTrack(VideoStreamTrack):
    kind = "video"
    VIDEO_CLOCK_RATE = 90000

    def __init__(
        self,
        video_path: str,
        audio_track: AvatarAudioTrack | None = None,
        avatar_id: str = "chinh",
        model: str = "wav2lip",
        fps: int = 25,
    ):
        super().__init__()
        self.video_path = video_path
        self.audio_track = audio_track
        self.avatar_id = avatar_id
        self.model_name = model
        self.fps = max(1, int(fps))
        self._pts_step = max(1, int(round(self.VIDEO_CLOCK_RATE / float(self.fps))))
        self._frame_idx = 0
        self._local_start: float | None = None
        self._avatar_lock = threading.Lock()
        self._utt_lock = threading.Lock()
        self._utterance_id = 0
        self._utt_frames: dict[int, np.ndarray] = {}
        self._utt_max_ready = -1
        self._utt_gate_open = False
        self._utt_total_frames = 0
        self._utt_total_with_fade = 0
        self._render_thread: threading.Thread | None = None
        self.last_sync_metrics: dict = {
            "video_pts_sec": 0.0,
            "audio_pts_sec": 0.0,
            "av_offset_ms": 0.0,
            "pair_index": -1,
            "active_speech": False,
            "audio_underruns": 0,
            "lip_frames_shown": 0,
            "fade_frames_shown": 0,
            "mid_utterance_idle_cuts": 0,
        }
        self._lip_frames_shown = 0
        self._fade_frames_shown = 0
        self._mid_utterance_idle_cuts = 0
        self.avatar = create_avatar(model=model, avatar_id=avatar_id, video_path=video_path)
        self._sent_first = False
        if self.audio_track is not None and hasattr(self.audio_track, "attach_video_track"):
            self.audio_track.attach_video_track(self)

    def clear_utterance(self):
        """Hủy tức thì câu đang render và dọn sạch khung hình cũ."""
        with self._utt_lock:
            self._utterance_id += 1
            self._utt_gate_open = False
            self._utt_frames.clear()
            self._utt_max_ready = -1
            self._utt_total_frames = 0
            self._utt_total_with_fade = 0
        with self._avatar_lock:
            if hasattr(self.avatar, "reset_state"):
                self.avatar.reset_state()

    def start_utterance_render(self, pcm_48k: np.ndarray, pcm_16k: np.ndarray):
        """Bắt đầu worker nền render câu nói theo batch FP16 (MuseTalk) hoặc từng khung (Wav2Lip/Ultralight)."""
        n_frames = pcm_48k.size // 1920
        if n_frames <= 0:
            return
        with self._utt_lock:
            self._utterance_id += 1
            utt_id = self._utterance_id
            self._utt_gate_open = False
            self._utt_frames.clear()
            self._utt_max_ready = -1
            self._utt_total_frames = n_frames
            self._utt_total_with_fade = n_frames + len(FADE_OUT_ALPHAS)
            self._lip_frames_shown = 0
            self._fade_frames_shown = 0
            self._mid_utterance_idle_cuts = 0

        th = threading.Thread(
            target=self._render_utterance_worker,
            args=(utt_id, pcm_48k.copy(), pcm_16k.copy()),
            daemon=True,
        )
        self._render_thread = th
        th.start()

    def _store_ready_frame(self, utt_id: int, k: int, frame_bgr: np.ndarray) -> bool:
        with self._utt_lock:
            if utt_id != self._utterance_id:
                return False
            self._utt_frames[k] = _prepare_frame(frame_bgr)
            if k > self._utt_max_ready:
                self._utt_max_ready = k
            return True

    def _open_utterance_gate(self, utt_id: int, pcm_48k: np.ndarray):
        with self._utt_lock:
            if utt_id != self._utterance_id or self._utt_gate_open:
                return
            self._utt_gate_open = True
        if self.audio_track is not None:
            self.audio_track.begin_continuous_utterance(utt_id, pcm_48k)

    def _reserve_base_indices(self, count: int) -> list[int]:
        with self._avatar_lock:
            if hasattr(self.avatar, "reserve_frame_sequence"):
                return self.avatar.reserve_frame_sequence(count)
            out = []
            for _ in range(count):
                idx, _ = self.avatar.next_base_frame()
                out.append(idx)
            return out

    def _render_musetalk_batched(self, utt_id: int, pcm_48k: np.ndarray, pcm_16k: np.ndarray, n_frames: int):
        n_fade = len(FADE_OUT_ALPHAS)
        with self._avatar_lock:
            if utt_id != self._utterance_id:
                return
            aud_chunks = self.avatar.extract_whisper_chunks(pcm_16k, n_frames)
        if not aud_chunks or utt_id != self._utterance_id:
            return

        base_indices = self._reserve_base_indices(n_frames + n_fade)
        ms_per_f = float(self.avatar.get_estimated_ms_per_frame())
        bs = max(1, int(getattr(self.avatar, "batch_size", 4)))

        if ms_per_f <= 38.0:
            stride = 1
            prebuf_target = min(n_frames, 7)  # ~280ms
        else:
            # RTX 3050 (~90-105ms/f FP16): render keyframe chẵn theo batch bs=4 + nội suy mượt khung lẻ.
            # Cộng thêm chi phí compose/prepare (~16ms/f) để ước lượng sát tốc độ thực, đảm bảo audio+video chạy mượt 100%.
            stride = 2 if n_frames >= 3 else 1
            est_infer = max(ms_per_f, 95.0)
            eff_ms = (est_infer / float(stride)) + 16.0
            extra_lead = int(math.ceil(n_frames * max(0.0, 1.0 - 36.0 / eff_ms)))
            prebuf_target = min(n_frames, max(8, extra_lead + 8))

        key_ks = list(range(0, n_frames, stride))
        if key_ks[-1] != n_frames - 1:
            key_ks.append(n_frames - 1)

        prev_k: int | None = None
        prev_pred: np.ndarray | None = None
        gate_opened = False
        t_start = time.perf_counter()

        for b_start in range(0, len(key_ks), bs):
            if utt_id != self._utterance_id:
                return
            batch_ks = key_ks[b_start : b_start + bs]
            batch_fidxs = [base_indices[k] for k in batch_ks]
            batch_auds = [aud_chunks[min(k, len(aud_chunks) - 1)] for k in batch_ks]

            with self._avatar_lock:
                if utt_id != self._utterance_id:
                    return
                preds = self.avatar.infer_batch_preds(batch_fidxs, batch_auds)

            if len(preds) != len(batch_ks):
                return

            for k_cur, pred_cur in zip(batch_ks, preds):
                if utt_id != self._utterance_id:
                    return
                # Nội suy mượt cho các khung giữa prev_k và k_cur (tránh nhảy khung)
                if prev_k is not None and prev_pred is not None and (k_cur - prev_k) > 1:
                    gap = k_cur - prev_k
                    for k_mid in range(prev_k + 1, k_cur):
                        w = (k_mid - prev_k) / float(gap)
                        mid_pred = cv2.addWeighted(prev_pred, 1.0 - w, pred_cur, w, 0)
                        mid_bgr = self.avatar.compose_frame(base_indices[k_mid], mid_pred, blend_alpha=1.0)
                        if not self._store_ready_frame(utt_id, k_mid, mid_bgr):
                            return

                cur_bgr = self.avatar.compose_frame(base_indices[k_cur], pred_cur, blend_alpha=1.0)
                if not self._store_ready_frame(utt_id, k_cur, cur_bgr):
                    return
                prev_k = k_cur
                prev_pred = pred_cur

                if not gate_opened and (k_cur + 1 >= prebuf_target or k_cur == n_frames - 1):
                    gate_opened = True
                    pre_ms = (time.perf_counter() - t_start) * 1000.0
                    logger.info(
                        f"MuseTalk mở cổng phát đồng thời (utt={utt_id}, frames={n_frames}, "
                        f"stride={stride}, bs={bs}, prebuf={k_cur + 1}, prebuf_ms={pre_ms:.0f}ms, "
                        f"est={self.avatar.get_estimated_ms_per_frame():.1f}ms/f)"
                    )
                    self._open_utterance_gate(utt_id, pcm_48k)

        # Cross-fade mượt 4 khung (160ms) ở cuối câu để miệng khép dần về trạng thái nghỉ
        if prev_pred is not None:
            for j, alpha in enumerate(FADE_OUT_ALPHAS):
                if utt_id != self._utterance_id:
                    return
                k_fade = n_frames + j
                fade_bgr = self.avatar.compose_frame(base_indices[k_fade], prev_pred, blend_alpha=alpha)
                self._store_ready_frame(utt_id, k_fade, fade_bgr)

        if not gate_opened:
            self._open_utterance_gate(utt_id, pcm_48k)

    def _render_utterance_worker(self, utt_id: int, pcm_48k: np.ndarray, pcm_16k: np.ndarray):
        n_frames = pcm_48k.size // 1920
        if n_frames <= 0:
            return

        # Ưu tiên pipeline batch FP16 cho MuseTalk
        if (
            hasattr(self.avatar, "infer_batch_preds")
            and hasattr(self.avatar, "extract_whisper_chunks")
            and getattr(self.avatar, "unet", None) is not None
            and getattr(self.avatar, "vae", None) is not None
            and getattr(self.avatar, "whisper", None) is not None
        ):
            try:
                self._render_musetalk_batched(utt_id, pcm_48k, pcm_16k, n_frames)
                return
            except Exception as exc:
                logger.warning(f"MuseTalk batch worker lỗi ({exc}) -> fallback từng khung.")

        # Wav2Lip / Ultralight: giữ active=True SUỐT câu nói (không bao giờ cắt về frame cười giữa câu)
        prebuf_target = min(n_frames, 6)  # 240ms
        n_fade = len(FADE_OUT_ALPHAS)
        use_mel = hasattr(self.avatar, "get_frame_from_mel")
        full_mel = None
        if use_mel:
            try:
                from avatars.wav2lip import audio as w2l_audio
                full_mel = w2l_audio.melspectrogram(pcm_16k)
            except Exception as exc:
                logger.warning(f"Không tính được full_mel ({exc}) -> chuyển sang get_frame.")
                use_mel = False

        base_indices = self._reserve_base_indices(n_frames + n_fade)
        last_spoken_bgr: np.ndarray | None = None
        gate_opened = False

        for k in range(n_frames):
            if utt_id != self._utterance_id:
                return
            with self._avatar_lock:
                if utt_id != self._utterance_id:
                    return
                if use_mel and full_mel is not None:
                    start = int(round(k * 80.0 / float(self.fps)))
                    mel_chunk = full_mel[:, start : start + 16]
                    frame_bgr = self.avatar.get_frame_from_mel(
                        mel_chunk,
                        active=True,
                        frame_idx=base_indices[k],
                        blend_alpha=1.0,
                    )
                else:
                    center = k * 1920 + 960
                    s0 = center - 14400
                    e0 = center + 4800
                    win = np.zeros(19200, dtype=np.int16)
                    src_s = max(0, s0)
                    src_e = min(pcm_48k.size, e0)
                    if src_e > src_s:
                        win[src_s - s0 : src_s - s0 + (src_e - src_s)] = pcm_48k[src_s:src_e]
                    try:
                        frame_bgr = self.avatar.get_frame(win, force_lip=True)
                    except TypeError:
                        frame_bgr = self.avatar.get_frame(win)

            last_spoken_bgr = frame_bgr
            if not self._store_ready_frame(utt_id, k, frame_bgr):
                return
            if not gate_opened and (k + 1 >= prebuf_target or k == n_frames - 1):
                gate_opened = True
                self._open_utterance_gate(utt_id, pcm_48k)

        # Cross-fade mượt 4 khung cuối câu về trạng thái nghỉ
        last_pred = getattr(self.avatar, "_prev_pred", None)
        for j, alpha in enumerate(FADE_OUT_ALPHAS):
            if utt_id != self._utterance_id:
                return
            fade_idx = base_indices[n_frames + j]
            if last_pred is not None and hasattr(self.avatar, "compose_frame"):
                with self._avatar_lock:
                    fade_bgr = self.avatar.compose_frame(fade_idx, last_pred, blend_alpha=alpha)
            elif last_spoken_bgr is not None:
                idle_f = self.avatar.frames[fade_idx]
                if idle_f.shape == last_spoken_bgr.shape:
                    fade_bgr = cv2.addWeighted(last_spoken_bgr, alpha, idle_f, 1.0 - alpha, 0)
                else:
                    fade_bgr = idle_f.copy()
            else:
                fade_bgr = self.avatar.frames[fade_idx].copy()
            self._store_ready_frame(utt_id, n_frames + j, fade_bgr)

        if not gate_opened:
            self._open_utterance_gate(utt_id, pcm_48k)

    def _get_master_start(self) -> float:
        if self.audio_track is not None and hasattr(self.audio_track, "get_master_start"):
            return self.audio_track.get_master_start()
        if self._local_start is None:
            self._local_start = time.perf_counter()
        return self._local_start

    def _next_idle_frame(self) -> np.ndarray:
        with self._avatar_lock:
            try:
                frame = self.avatar.get_frame(None, force_lip=False)
            except TypeError:
                frame = self.avatar.get_frame(None)
        return _prepare_frame(frame)

    def next_synced_frame(self, consume_audio: bool = False, n_chunks: int = 2) -> np.ndarray:
        """Dùng cho fallback MJPEG (/video_feed)."""
        if self.audio_track is not None:
            window, active_speech = self.audio_track.get_window_for_video(
                consume=consume_audio, n_chunks=n_chunks
            )
        else:
            window, active_speech = None, False
        with self._avatar_lock:
            try:
                frame = self.avatar.get_frame(window, force_lip=active_speech)
            except TypeError:
                frame = self.avatar.get_frame(window)
        return _prepare_frame(frame)

    async def recv(self):
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(1.0 / float(self.fps))
            return None
        master_start = self._get_master_start()
        period = 1.0 / float(self.fps)
        target_ts = master_start + self._frame_idx * period
        wait = target_ts - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        elif wait < -period:
            self._frame_idx = int((time.perf_counter() - master_start) / period)

        video_pts = self._frame_idx * self._pts_step
        video_pts_sec = video_pts / float(self.VIDEO_CLOCK_RATE)
        audio_pts_sec = (
            self.audio_track.current_play_sample() / float(self.audio_track.sample_rate)
            if self.audio_track is not None
            else video_pts_sec
        )

        frame_bgr = None
        active_speech = False
        pair_index = -1
        av_offset_ms = (video_pts_sec - audio_pts_sec) * 1000.0

        with self._utt_lock:
            gate_open = self._utt_gate_open
            cur_utt_id = self._utterance_id
            total_speech = self._utt_total_frames
            total_with_fade = self._utt_total_with_fade

        if gate_open and self.audio_track is not None:
            started, played_samples, _ = self.audio_track.get_utterance_playback_state(cur_utt_id)
            if started:
                target_k = played_samples // 1920
                if target_k < total_with_fade:
                    with self._utt_lock:
                        cand = self._utt_frames.get(target_k)
                        if cand is None and self._utt_max_ready >= 0:
                            # Giữ khung lip-sync gần nhất nếu GPU chưa xong batch cuối — KHÔNG nhảy về idle
                            cand = self._utt_frames.get(self._utt_max_ready)
                        # Dọn khung cũ tiết kiệm RAM (KHÔNG bao giờ xóa _utt_max_ready để không bị cắt về idle giữa câu)
                        stale = [
                            key for key in self._utt_frames.keys()
                            if key < target_k - 2 and key != self._utt_max_ready
                        ]
                        for key in stale:
                            self._utt_frames.pop(key, None)
                    if cand is not None:
                        frame_bgr = cand
                        pair_index = target_k
                        active_speech = target_k < total_speech
                        if active_speech:
                            self._lip_frames_shown += 1
                        else:
                            self._fade_frames_shown += 1
                        av_offset_ms = (target_k * period - (played_samples / 48000.0)) * 1000.0
                    else:
                        self._mid_utterance_idle_cuts += 1
                else:
                    # Hoàn tất toàn bộ câu nói + 4 khung cross-fade -> chuyển mượt về idle
                    with self._utt_lock:
                        if self._utterance_id == cur_utt_id:
                            self._utt_gate_open = False
                            self._utt_frames.clear()
                            self._utt_max_ready = -1

        if frame_bgr is None:
            frame_bgr = await asyncio.to_thread(self._next_idle_frame)

        a_stats = self.audio_track.get_audio_stats() if self.audio_track is not None else {}
        self.last_sync_metrics = {
            "video_pts_sec": video_pts_sec,
            "audio_pts_sec": audio_pts_sec,
            "av_offset_ms": av_offset_ms,
            "pair_index": pair_index,
            "active_speech": active_speech,
            "audio_underruns": int(a_stats.get("underruns", 0)),
            "lip_frames_shown": self._lip_frames_shown,
            "fade_frames_shown": self._fade_frames_shown,
            "mid_utterance_idle_cuts": self._mid_utterance_idle_cuts,
        }
        if not self._sent_first:
            self._sent_first = True
            logger.info(
                f"Phát khung hình WebRTC đầu tiên ({self.avatar_id} / {self.model_name}, "
                f"{frame_bgr.shape[1]}x{frame_bgr.shape[0]}, {self.fps}fps)"
            )
        video_frame = VideoFrame.from_ndarray(frame_bgr, format="bgr24").reformat(format="yuv420p")
        video_frame.pts = video_pts
        video_frame.time_base = Fraction(1, self.VIDEO_CLOCK_RATE)
        self._frame_idx += 1
        return video_frame
