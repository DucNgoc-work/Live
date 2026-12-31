import asyncio
import queue
import threading
import time
from fractions import Fraction
import cv2
import numpy as np
from avatars import create_avatar
from config import CONFIG
from utils.audio import sanitize_pcm16_for_webrtc, trim_silence_pcm
from utils.logger import get_logger
from utils.speech_activity import blend_envelope, speech_mask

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


IDLE_DISSOLVE = 4  # số khung hòa hình ngắn khi câu bị ngắt giữa chừng
_SYNC_CFG = CONFIG.get("sync") or {}
_SILENCE_FADE_N = max(3, min(12, int(_SYNC_CFG.get("silence_fade_frames", 7))))
SPEECH_FADE_IN_FRAMES = max(2, min(8, int(_SYNC_CFG.get("speech_fade_in_frames", 4))))
FADE_OUT_ALPHAS = tuple(
    round(0.5 * (1.0 + float(np.cos(np.pi * (j + 1) / (_SILENCE_FADE_N + 1)))), 3)
    for j in range(_SILENCE_FADE_N)
)


def sync_offset_ms(model: str) -> float:
    """audio_video_sync_offset (ms) trong config.yaml. Dương: hình miệng muộn hơn; âm: hình miệng sớm hơn."""
    per_model = _SYNC_CFG.get("per_model") or {}
    value = float(_SYNC_CFG.get("audio_video_sync_offset") or 0.0) + float(per_model.get(model) or 0.0)
    return max(-300.0, min(300.0, value))


_WEBRTC_MAX_DIM = max(640, min(1920, int((CONFIG.get("webrtc") or {}).get("max_dim", 960) or 960)))


def _prepare_frame(frame: np.ndarray, max_dim: int = _WEBRTC_MAX_DIM) -> np.ndarray:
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
        self._pause_requested = False
        self._paused_at: int | None = None  # PTS lúc bắt đầu dừng
        self._paused_played: int = 0  # số mẫu của câu đã phát trước khi dừng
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

    def begin_continuous_utterance(self, utt_id: int, pcm_48k: np.ndarray, min_start_pts: int = 0):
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
            # Câu nói luôn bắt đầu đúng mốc của một khung hình: khung k và mẫu k*1920 có cùng PTS
            spv = self.samples_per_video_frame
            start_pts = -(-max(self._pts, int(min_start_pts)) // spv) * spv
            for _ in range((start_pts - self._pts) // self.samples_per_frame):
                self._utt_audio_queue.put_nowait((-1, np.zeros(self.samples_per_frame, dtype=np.int16)))
            self._active_utt_id = int(utt_id)
            self._active_utt_start_pts = start_pts
            self._pause_requested = False
            self._paused_at = None
            self._active_utt_total_samples = arr.size
            self._utt_emitted_packets = 0
            self._utt_underruns = 0
            for pkt in packets:
                self._utt_audio_queue.put_nowait((int(utt_id), pkt))

    def set_paused(self, paused: bool):
        """Tạm dừng / phát tiếp câu đang nói. Tiếng và hình cùng dừng tại đúng ranh giới một khung hình."""
        with self._utt_audio_lock:
            self._pause_requested = bool(paused)

    def _update_pause_locked(self) -> bool:
        """Gọi trước khi phát gói tại self._pts. True nếu gói này phải im lặng vì đang tạm dừng."""
        on_grid = self._pts % self.samples_per_video_frame == 0
        if self._paused_at is None:
            played = self._pts - self._active_utt_start_pts
            inside = self._active_utt_id >= 0 and 0 <= played < self._active_utt_total_samples
            if self._pause_requested and inside and on_grid:
                self._paused_at, self._paused_played = self._pts, played
        elif not self._pause_requested and on_grid:
            self._active_utt_start_pts = self._pts - self._paused_played
            self._paused_at = None
        return self._paused_at is not None

    def utterance_frame(self, utt_id: int, pts_48k: int) -> tuple[int, int] | None:
        """(khung miệng phải hiện tại pts_48k, số mẫu của câu ở mốc đó); None nếu câu chưa được phát."""
        with self._utt_audio_lock:
            if self._active_utt_id != int(utt_id):
                return None
            if self._paused_at is not None and pts_48k >= self._paused_at:
                offset = self._paused_played
            else:
                offset = pts_48k - self._active_utt_start_pts
        return offset // self.samples_per_video_frame, offset

    def speech_state(self) -> dict:
        """idle | preparing | playing | paused, kèm vị trí và thời lượng (giây)."""
        preparing = bool(self._video_track is not None and getattr(self._video_track, "_awaiting_gate", False))
        with self._utt_audio_lock:
            total = self._active_utt_total_samples if self._active_utt_id >= 0 else 0
            paused = self._paused_at is not None
            played = self._paused_played if paused else self._pts - self._active_utt_start_pts
        if preparing:
            state = "preparing"
        elif total and played < total:
            state = "paused" if paused else "playing"
        else:
            state = "idle"
        rate = float(self.sample_rate)
        return {"state": state, "position": max(0, min(played, total)) / rate, "duration": total / rate}

    def get_utterance_start(self, utt_id: int) -> int | None:
        """PTS (mẫu 48 kHz) của mẫu âm thanh đầu tiên trong câu, None nếu câu chưa được phát."""
        with self._utt_audio_lock:
            return self._active_utt_start_pts if self._active_utt_id == int(utt_id) else None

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
        if self._video_track is not None and arr.size:
            self._video_track.start_clock_render(arr, self._clock_offset_sec)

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

    def get_playback_frame(self, consume: bool = False, n_chunks: int = 2) -> int | None:
        """Chỉ số khung hình ứng với âm thanh đang phát ở chế độ MJPEG, None khi không phát."""
        if self._clock_pcm is not None and self.is_clock_playing:
            elapsed = (time.perf_counter() - self._clock_started_at) * self._clock_rate
            return int((self._clock_offset_sec + elapsed) * self.video_fps)
        if consume and (time.time() - self._last_recv_ts > 0.5):
            for _ in range(max(1, min(int(n_chunks), 8))):
                try:
                    c = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    c = np.zeros(self.samples_per_frame, dtype=np.int16)
                self.latest_chunk = c
                self._push_recent(c)
                self._pts += self.samples_per_frame
        if self._speech_pcm.size and self._speech_start_pts <= self._pts < self._speech_end_pts:
            return (self._pts - self._speech_start_pts) // self.samples_per_video_frame
        return None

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
            self._pause_requested = False
            self._paused_at = None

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
            was_paused = self._paused_at is not None
            paused = self._update_pause_locked()
            try:
                if paused:
                    chunk = np.zeros(self.samples_per_frame, dtype=np.int16)
                    if not was_paused:
                        # Tắt dần 5 ms để không nghe tiếng bụp
                        chunk[:240] = (float(self.latest_chunk[-1]) * np.linspace(1.0, 0.0, 240)).astype(np.int16)
                    pkt_utt = -1
                else:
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
        avatar=None,
    ):
        """avatar: nhân vật đã nạp sẵn (lấy lại từ phiên trước) để không phải nạp model lần nữa."""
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
        self._spf = max(1, int(round(48000 / float(self.fps))))
        self._idle_queue: list[int] = []
        self._shown_base: tuple[int, int] | None = None
        self._idle_phase: float | None = None  # vị trí trong vòng lặp hình chờ
        self._last_shown: np.ndarray | None = None
        self._dissolve: tuple[np.ndarray, int] | None = None  # (khung cũ, số khung hòa hình còn lại)
        self._base_indices: list[int] = []
        self._lead_ms = 250.0
        self._enc_ms = 0.0
        self._pts_shift = 0
        self._last_pts = -1
        self._sent_target_ts: float | None = None
        self._awaiting_gate = False
        self.last_used_ts = time.time()
        self.released = False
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
        self._audiotype = 1
        self._utterance_audiotype: int | None = None
        self._idle_tick = 0
        self.avatar = avatar if avatar is not None else create_avatar(model=model, avatar_id=avatar_id, video_path=video_path)
        self._sent_first = False
        if self.audio_track is not None and hasattr(self.audio_track, "attach_video_track"):
            self.audio_track.attach_video_track(self)

    @property
    def model_ready(self) -> bool:
        return bool(self.avatar is not None and getattr(self.avatar, "ready", False))

    def set_audiotype(self, audiotype: int):
        at = max(0, min(2, int(audiotype)))
        self._audiotype = at
        if self.avatar is not None and hasattr(self.avatar, "set_audiotype"):
            self.avatar.set_audiotype(at)

    def set_utterance_audiotype(self, audiotype: int | None):
        self._utterance_audiotype = None if audiotype is None else max(0, min(2, int(audiotype)))

    def detach_avatar(self):
        """Dừng track nhưng giữ nguyên model trên GPU để phiên kế tiếp dùng lại."""
        if self.released:
            return None
        self.released = True
        self.clear_utterance()
        with self._avatar_lock:
            avatar, self.avatar = self.avatar, None
        return avatar

    def release(self):
        """Dừng worker rồi trả VRAM của model. Phải gọi trước khi nạp model khác."""
        if self.released:
            return
        self.released = True
        self.clear_utterance()
        with self._avatar_lock:
            avatar, self.avatar = self.avatar, None
        if avatar is not None:
            avatar.release()

    def clear_utterance(self):
        """Hủy tức thì câu đang render và dọn sạch khung hình cũ."""
        with self._utt_lock:
            had_utt = self._utt_total_with_fade > 0
            self._utterance_id += 1
            self._reset_utterance_locked()
            avatar, shown = self.avatar, self._shown_base
        if avatar is not None:
            if had_utt and shown is not None and avatar.idle_range is None:
                # Đi tiếp từ đúng tư thế đang hiển thị, không nhảy tới cuối dãy đã đặt trước
                avatar.seek_base_frame(shown[0] + shown[1], shown[1])
            avatar.reset_state()

    def _reset_utterance_locked(self):
        self._utt_gate_open = False
        self._awaiting_gate = False
        self._utt_frames.clear()
        self._utt_max_ready = -1
        self._utt_total_frames = 0
        self._utt_total_with_fade = 0
        self._idle_queue = []
        self._base_indices = []

    def _start_render(self, pcm_48k: np.ndarray, first_k: int, use_gate: bool):
        n_frames = pcm_48k.size // self._spf
        avatar = self.avatar
        if n_frames <= first_k or avatar is None:
            return
        n_fade = len(FADE_OUT_ALPHAS)
        # Trong lúc chờ khung miệng đầu tiên, đầu vẫn chuyển động tiếp và tới đúng tư thế mở đầu câu
        lead = max(1, int(np.ceil(self._lead_ms / 1000.0 * self.fps))) if use_gate else 0
        count = lead + n_frames - first_k + n_fade
        if avatar.idle_range is not None:
            shown = self._shown_base or (avatar.idle_range[0], 1)
            seq = avatar.plan_speech_sequence(shown[0], shown[1], count)
        else:
            seq = avatar.reserve_frame_sequence(count)
        with self._utt_lock:
            self._utterance_id += 1
            utt_id = self._utterance_id
            self._reset_utterance_locked()
            self._awaiting_gate = use_gate
            self._idle_queue = seq[:lead]
            self._base_indices = [seq[lead]] * first_k + seq[lead:]
            self._utt_total_frames = n_frames
            self._utt_total_with_fade = n_frames + n_fade
            self._lip_frames_shown = 0
            self._fade_frames_shown = 0
            self._mid_utterance_idle_cuts = 0
            base = self._base_indices
        th = threading.Thread(
            target=self._render_utterance_worker,
            args=(utt_id, avatar, pcm_48k.copy(), base, first_k, use_gate),
            daemon=True,
        )
        self._render_thread = th
        th.start()

    def start_utterance_render(self, pcm_48k: np.ndarray, pcm_16k: np.ndarray | None = None):
        """Render câu nói theo lô ở luồng nền; âm thanh được mở khi đã đủ khung đệm."""
        self._start_render(np.asarray(pcm_48k, dtype=np.int16), 0, True)

    def start_clock_render(self, pcm_48k: np.ndarray, offset_sec: float):
        """Chế độ MJPEG: trình duyệt tự phát âm thanh, khung hình được lấy theo đồng hồ đó."""
        pcm = np.asarray(pcm_48k, dtype=np.int16)
        pcm = np.pad(pcm, (0, -pcm.size % self._spf))
        first_k = int((max(0.0, offset_sec) + self._lead_ms / 1000.0) * self.fps)
        self._start_render(pcm, min(first_k, max(0, pcm.size // self._spf - 1)), False)

    def _store_ready_frame(self, utt_id: int, k: int, frame_bgr: np.ndarray) -> bool:
        ready = _prepare_frame(frame_bgr)
        with self._utt_lock:
            if utt_id != self._utterance_id:
                return False
            self._utt_frames[k] = ready
            if k > self._utt_max_ready:
                self._utt_max_ready = k
            return True

    def _open_utterance_gate(self, utt_id: int, pcm_48k: np.ndarray):
        with self._utt_lock:
            if utt_id != self._utterance_id or self._utt_gate_open:
                return
            if self.audio_track is not None:
                self.audio_track.begin_continuous_utterance(
                    utt_id, pcm_48k, min_start_pts=self._frame_idx * self._spf
                )
            self._utt_gate_open = True
            self._awaiting_gate = False

    def _select_keyframes(self, first_k: int, n_frames: int, ms_per_frame: float) -> list[int]:
        """Các khung thật sự chạy qua model. GPU đủ nhanh: mọi khung. Không đủ: bỏ bớt vừa đủ để kịp
        thời gian thực, không bao giờ bỏ hai khung liền nhau; khung bị bỏ được nội suy."""
        budget = 0.85 * 1000.0 / self.fps
        ratio = min(1.0, max(0.5, budget / max(1.0, ms_per_frame)))
        keys, acc = [first_k], 0.0
        for k in range(first_k + 1, n_frames):
            acc += ratio
            if acc >= 1.0 - 1e-6 or k == n_frames - 1 or k - keys[-1] >= 2:
                acc = max(0.0, acc - 1.0)
                keys.append(k)
        return keys

    def _render_utterance_worker(self, utt_id, avatar, pcm_48k, base, first_k, use_gate):
        try:
            self._render_batched(utt_id, avatar, pcm_48k, base, first_k, use_gate)
        except Exception as exc:
            if utt_id == self._utterance_id:
                logger.exception(f"Lỗi render câu nói ({self.model_name}): {exc}")
        finally:
            # Dù render lỗi, tiếng nói vẫn phải được phát
            if use_gate:
                self._open_utterance_gate(utt_id, pcm_48k)

    def _render_fallback(self, utt_id, avatar, pcm_16k, base, first_k, n_frames, use_gate, pcm_48k):
        """Model chưa sẵn sàng: mở miệng theo âm lượng trên khung gốc."""
        spf = 16000 // self.fps
        for k in range(first_k, n_frames):
            seg = pcm_16k[k * spf:(k + 1) * spf]
            rms = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
            frame = avatar._audio_reactive_mouth(avatar.frames[base[k]].copy(), base[k], rms)
            if not self._store_ready_frame(utt_id, k, frame):
                return
            if use_gate and k - first_k >= 4:
                self._open_utterance_gate(utt_id, pcm_48k)
        for j in range(len(FADE_OUT_ALPHAS)):
            self._store_ready_frame(utt_id, n_frames + j, avatar.frames[base[n_frames + j]].copy())

    def _render_batched(self, utt_id, avatar, pcm_48k, base, first_k, use_gate):
        t_start = time.perf_counter()
        n_frames = pcm_48k.size // self._spf
        pcm_16k = pcm_48k[: pcm_48k.size // 3 * 3].reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0
        if not getattr(avatar, "ready", False):
            self._render_fallback(utt_id, avatar, pcm_16k, base, first_k, n_frames, use_gate, pcm_48k)
            return

        speech = speech_mask(
            pcm_16k, n_frames, self.fps,
            threshold_db=float(_SYNC_CFG.get("silence_threshold_db", -42.0)),
            min_silence_ms=float(_SYNC_CFG.get("min_silence_ms", 200.0)),
        )
        spf_16k = 16000 // self.fps
        padded_16k = np.pad(pcm_16k, (0, max(0, n_frames * spf_16k - pcm_16k.size)))
        rms_arr = np.sqrt(
            np.mean(padded_16k[: n_frames * spf_16k].reshape(n_frames, spf_16k) ** 2, axis=1)
        ).astype(np.float32)
        eff_at = self._utterance_audiotype if self._utterance_audiotype is not None else self._audiotype
        self._utterance_audiotype = None
        alphas = blend_envelope(
            speech,
            avatar.mouth_closed(base[:n_frames]),
            fade_in_frames=SPEECH_FADE_IN_FRAMES,
        )
        with self._avatar_lock:
            if utt_id != self._utterance_id:
                return
            avatar.reset_state()
            if hasattr(avatar, "set_audiotype"):
                avatar.set_audiotype(eff_at)
            # offset của bộ trích đặc trưng tính theo âm thanh: lấy tiếng muộn hơn = miệng sớm hơn
            chunks = avatar.extract_audio_chunks(pcm_16k, n_frames, offset_ms=-sync_offset_ms(self.model_name))

        compose_ms = 6.0
        infer_ms = float(avatar._avg_ms_per_frame)
        keys = self._select_keyframes(first_k, n_frames, infer_ms + 2.0 * compose_ms)
        full_bs = max(1, int(avatar.batch_size))
        remain = max(1, n_frames - first_k)
        eff_ms = (len(keys) / float(remain)) * infer_ms + compose_ms
        period_ms = 1000.0 / float(self.fps)
        if eff_ms <= period_ms * 0.85:
            prebuf = min(remain, 5)
        else:
            deficit = int(np.ceil(remain * max(0.0, 1.0 - (period_ms * 0.92) / max(eff_ms, 1.0))))
            prebuf = min(remain, max(8, min(35, deficit + 8)))
        self._last_open_k = first_k + prebuf - 1
        prev_k: int | None = None
        prev_pred: np.ndarray | None = None
        opened = not use_gate
        pos = 0

        def emit(k: int, pred: np.ndarray) -> bool:
            a = float(alphas[k])
            if a > 0.01:
                frame = avatar.compose_frame(
                    base[k], pred, a,
                    rms_env=float(rms_arr[k]),
                    motion_frame_idx=k,
                    audiotype=eff_at,
                )
            else:
                frame = avatar._apply_natural_head_motion(
                    avatar.frames[base[k]], float(rms_arr[k]), k, audiotype=0
                )
            return self._store_ready_frame(utt_id, k, frame)

        while pos < len(keys):
            # Lô đầu nhỏ để có hình sớm, các lô sau đủ cỡ để tận dụng GPU
            size = min(4, full_bs) if pos == 0 else full_bs
            batch = keys[pos:pos + size]
            pos += len(batch)
            with self._avatar_lock:
                if utt_id != self._utterance_id or self.released:
                    return
                need = [k for k in batch if alphas[k] > 0.01]
                # Luôn giữ đúng cỡ lô đã làm nóng: cudnn.benchmark phải dò lại (khựng) mỗi khi cỡ lô đổi
                fill = need + need[-1:] * (size - len(need))
                done = {}
                if fill:
                    preds = avatar.infer_batch_preds([base[k] for k in fill], [chunks[k] for k in fill])
                    done = dict(zip(need, preds))
            for k in batch:
                pred = done.get(k)
                if prev_k is not None and k - prev_k > 1:
                    p0 = prev_pred if prev_pred is not None else pred
                    p1 = pred if pred is not None else prev_pred
                    snap_sharp = False
                    if p0 is not None and p1 is not None and p1 is not p0 and p0.shape == p1.shape:
                        h2 = p0.shape[0] // 2
                        diff = float(np.abs(p0[h2:].astype(np.int16) - p1[h2:].astype(np.int16)).mean())
                        snap_sharp = diff > 2.0
                    for mid in range(prev_k + 1, k):
                        if p0 is None:
                            ok = self._store_ready_frame(utt_id, mid, avatar.frames[base[mid]])
                        else:
                            w = (mid - prev_k) / float(k - prev_k)
                            if p1 is p0:
                                interp = p0
                            elif snap_sharp:
                                interp = p0 if w < 0.5 else p1
                            else:
                                interp = cv2.addWeighted(p0, 1.0 - w, p1, w, 0)
                            ok = emit(mid, interp)
                        if not ok:
                            return
                if pred is not None:
                    if not emit(k, pred):
                        return
                elif not self._store_ready_frame(utt_id, k, avatar.frames[base[k]]):
                    return
                prev_k, prev_pred = k, pred
                if not opened and k - first_k + 1 >= prebuf:
                    opened = True
                    self._last_open_k = k
                    lead = (time.perf_counter() - t_start) * 1000.0
                    self._lead_ms = 0.5 * self._lead_ms + 0.5 * min(1000.0, lead)
                    self._open_utterance_gate(utt_id, pcm_48k)
                    logger.info(
                        f"{self.model_name}: mở câu {utt_id} ({n_frames} khung, {len(keys)} khung qua model) "
                        f"sau {lead:.0f}ms"
                    )

        # Khép dần về khung gốc sau âm cuối
        last_alpha = float(alphas[n_frames - 1])
        for j, fade in enumerate(FADE_OUT_ALPHAS):
            idx = base[n_frames + j]
            if prev_pred is None or last_alpha <= 0.01:
                frame = avatar._apply_natural_head_motion(avatar.frames[idx], 0.0, n_frames + j, audiotype=0)
            else:
                frame = avatar.compose_frame(
                    idx, prev_pred, fade * last_alpha,
                    rms_env=0.0, motion_frame_idx=n_frames + j, audiotype=0,
                )
            if not self._store_ready_frame(utt_id, n_frames + j, frame):
                return

        total_ms = (time.perf_counter() - t_start) * 1000.0
        eff_ms_actual = total_ms / max(1, n_frames)
        infer_ms_avg = float(avatar._avg_ms_per_frame)
        eff_fps = 1000.0 / max(1e-3, eff_ms_actual)
        if eff_ms_actual > period_ms:
            logger.warning(
                f"{self.model_name}: render chậm hơn 25 FPS (infer_ms_avg={infer_ms_avg:.1f}ms, "
                f"eff_ms={eff_ms_actual:.1f}ms, {eff_fps:.1f} FPS, {n_frames} khung)"
            )
        else:
            logger.info(
                f"{self.model_name}: render xong câu {utt_id} (infer_ms_avg={infer_ms_avg:.1f}ms, "
                f"eff_ms={eff_ms_actual:.1f}ms, {eff_fps:.1f} FPS, {n_frames} khung)"
            )

    def _get_master_start(self) -> float:
        if self.audio_track is not None and hasattr(self.audio_track, "get_master_start"):
            return self.audio_track.get_master_start()
        if self._local_start is None:
            self._local_start = time.perf_counter()
        return self._local_start

    def _note_base(self, idx: int):
        prev = self._shown_base
        step = 1 if prev is None else (idx - prev[0])
        direction = prev[1] if (prev is not None and step == 0) else (1 if step > 0 else -1)
        self._shown_base = (idx, direction)

    def _next_idle_frame(self) -> np.ndarray:
        """Khung nghỉ. Không giữ khóa GPU nên hình không khựng khi model đang tính lô đầu của câu."""
        avatar = self.avatar
        if avatar is None:
            return np.zeros((540, 960, 3), dtype=np.uint8)
        with self._utt_lock:
            pending = self._awaiting_gate
            if pending and self._idle_queue:
                idx = self._idle_queue.pop(0)
            elif pending and self._shown_base is not None:
                idx = self._shown_base[0]
            else:
                idx = None
        if idx is None and avatar.idle_range is not None:
            return self._idle_loop_frame(avatar)
        self._idle_phase = None
        if idx is None:
            idx = avatar.reserve_frame_sequence(1)[0]
        self._note_base(idx)
        return _prepare_frame(avatar.frames[idx])

    def _idle_loop_frame(self, avatar) -> np.ndarray:
        """Hình chờ: đung đưa chậm trong đoạn khung gốc khép miệng, dùng chỉ số nguyên (không trộn mờ)."""
        a, b = avatar.idle_range
        speed = max(0.5, float(getattr(avatar, "gesture_speed", 1.0)))
        cycle = max(100.0, 4.0 * max(1, b - a)) / speed  # số khung cho một vòng đi và về
        if self._idle_phase is None:
            shown = self._shown_base
            if shown is not None and not a - 1 <= shown[0] <= b + 1 and self._last_shown is not None:
                # Câu bị ngắt giữa chừng ở tư thế khác: hòa hình ngắn thay vì nhảy
                self._dissolve = (self._last_shown, IDLE_DISSOLVE)
            at = float(np.clip(((shown[0] if shown else a) - a) / float(max(1, b - a)), 0.0, 1.0))
            phase = float(np.arccos(1.0 - 2.0 * at)) / (2.0 * np.pi)
            self._idle_phase = phase if (shown is None or shown[1] >= 0) else 1.0 - phase
        self._idle_phase = (self._idle_phase + 1.0 / cycle) % 1.0
        self._idle_tick += 1
        pos = a + (b - a) * 0.5 * (1.0 - float(np.cos(2.0 * np.pi * self._idle_phase)))
        idx = min(b, max(a, int(round(pos))))
        frame = avatar._apply_natural_head_motion(avatar.frames[idx], 0.0, self._idle_tick, audiotype=0)
        self._shown_base = (idx, 1 if self._idle_phase < 0.5 else -1)
        frame = _prepare_frame(frame)
        if self._dissolve is not None:
            old, left = self._dissolve
            if old.shape == frame.shape:
                frame = cv2.addWeighted(old, left / (IDLE_DISSOLVE + 1.0), frame, 1.0 - left / (IDLE_DISSOLVE + 1.0), 0)
            self._dissolve = (old, left - 1) if left > 1 else None
        return frame

    def _pick_frame(self, k: int) -> tuple[np.ndarray | None, bool]:
        """(khung k hoặc khung gần nhất trước nó, câu đã hết chưa)."""
        with self._utt_lock:
            total = self._utt_total_with_fade
            if total <= 0 or k >= total:
                if total > 0:
                    self._reset_utterance_locked()
                return None, True
            if k < 0:
                return None, False
            shown_k = k if k in self._utt_frames else max((i for i in self._utt_frames if i < k), default=-1)
            frame = self._utt_frames.get(shown_k)
            for key in [i for i in self._utt_frames if i < shown_k - 5]:
                self._utt_frames.pop(key, None)
            if frame is not None and shown_k < len(self._base_indices):
                self._note_base(self._base_indices[shown_k])
                self._idle_phase = self._dissolve = None
                self._last_shown = frame
            if shown_k != k:
                self._mid_utterance_idle_cuts += 1
        return frame, False

    def next_synced_frame(self, consume_audio: bool = False, n_chunks: int = 2) -> np.ndarray:
        """Dùng cho fallback MJPEG (/video_feed)."""
        self.last_used_ts = time.time()
        k = self.audio_track.get_playback_frame(consume_audio, n_chunks) if self.audio_track is not None else None
        if k is not None:
            frame, _ = self._pick_frame(k)
            if frame is not None:
                return frame
        elif self._utt_total_with_fade > 0 and not self._awaiting_gate and not self._utt_gate_open:
            with self._utt_lock:
                self._reset_utterance_locked()
        return self._next_idle_frame()

    async def recv(self):
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(1.0 / float(self.fps))
            return None
        entered = time.perf_counter()
        if self._sent_target_ts is not None:
            # aiortc gắn mốc NTP của RTCP SR sau khi mã hóa xong, nên trình duyệt hiểu hình bị trễ đúng bằng
            # thời gian chuẩn bị + mã hóa. Đo thời gian đó và cộng vào PTS để tiếng và hình ghép lại đúng mốc.
            enc = max(0.0, min(80.0, (entered - self._sent_target_ts) * 1000.0))
            self._enc_ms = enc if self._enc_ms == 0.0 else 0.95 * self._enc_ms + 0.05 * enc
        master_start = self._get_master_start()
        period = 1.0 / float(self.fps)
        target_ts = master_start + self._frame_idx * period
        wait = target_ts - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        elif wait < -period:
            self._frame_idx = int((time.perf_counter() - master_start) / period)

        self._sent_target_ts = max(target_ts, entered)
        self.last_used_ts = time.time()
        frame_idx = self._frame_idx
        video_pts_sec = frame_idx / float(self.fps)
        audio_pts_sec = (
            self.audio_track.current_play_sample() / float(self.audio_track.sample_rate)
            if self.audio_track is not None
            else video_pts_sec
        )

        frame_bgr = None
        active_speech = False
        pair_index = -1
        av_offset_ms = 0.0

        with self._utt_lock:
            gate_open = self._utt_gate_open
            cur_utt_id = self._utterance_id
            total_speech = self._utt_total_frames

        if gate_open and self.audio_track is not None:
            at = self.audio_track.utterance_frame(cur_utt_id, frame_idx * self._spf)
            if at is not None:
                # Khung k và mẫu âm thanh k*1920 của câu có cùng PTS trên đồng hồ chung
                target_k, offset = at
                frame_bgr, _ = self._pick_frame(target_k)
                if frame_bgr is not None:
                    pair_index = target_k
                    active_speech = target_k < total_speech
                    if active_speech:
                        self._lip_frames_shown += 1
                    else:
                        self._fade_frames_shown += 1
                    av_offset_ms = (target_k * self._spf - offset) / 48.0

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
        if not active_speech:
            self._pts_shift = int(self._enc_ms * self.VIDEO_CLOCK_RATE / 1000.0)
        pts = max(self._last_pts + 1, frame_idx * self._pts_step + self._pts_shift)
        self._last_pts = pts
        video_frame.pts = pts
        video_frame.time_base = Fraction(1, self.VIDEO_CLOCK_RATE)
        self._frame_idx = frame_idx + 1
        return video_frame
