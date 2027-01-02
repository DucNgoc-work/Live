import asyncio
import os
import time
from fractions import Fraction
import cv2
import numpy as np
import torch
from avatars import create_avatar
from config import CONFIG, get_lip_offset_frames, get_model_offset_ms
from utils.device import auto_batch_size, has_cuda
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


VIDEO_CLOCK_RATE = 90000
VIDEO_TIME_BASE = Fraction(1, VIDEO_CLOCK_RATE)
_DTLS_PATCHED = False


def patch_aiortc_dtls() -> bool:
    """
    Sửa lỗi tương thích nghiêm trọng giữa aiortc 1.15.0 và OpenSSL 3.5+ (pyOpenSSL 26+ / cryptography 51+):
    OpenSSL 3.5 gửi DTLS ClientHello dài 1.656 byte (PQ hybrid), trong khi aiortc gốc gọi
    self._ssl.bio_read(1500) duy nhất 1 lần -> cắt cụt gói DTLS -> kẹt "connecting" & timeout sau 8s!
    """
    global _DTLS_PATCHED
    if _DTLS_PATCHED or not HAS_WEBRTC_MEDIA:
        return _DTLS_PATCHED
    try:
        from OpenSSL import SSL
        from aiortc.rtcdtlstransport import RTCDtlsTransport

        async def _patched_write_ssl(self) -> None:
            while True:
                try:
                    data = self._ssl.bio_read(4096)
                except SSL.Error:
                    break
                if not data:
                    break
                await self.transport._send(data)
                self._RTCDtlsTransport__tx_bytes += len(data)
                self._RTCDtlsTransport__tx_packets += 1

        RTCDtlsTransport._write_ssl = _patched_write_ssl
        _DTLS_PATCHED = True
        logger.info("Đã vá aiortc DTLS _write_ssl (bio_read 4096 loop) -> tương thích OpenSSL 3.5+ / Chrome / Edge.")
    except Exception as exc:
        logger.warning(f"Không vá được aiortc DTLS _write_ssl: {exc}")
    return _DTLS_PATCHED


if HAS_WEBRTC_MEDIA:
    patch_aiortc_dtls()


def configure_webrtc_bitrate(
    min_bps: int | None = None,
    default_bps: int | None = None,
    max_bps: int | None = None,
) -> tuple[int, int, int]:
    """
    Nâng bitrate mặc định của aiortc (mặc định gốc chỉ 500kbps VP8 / 1Mbps H264 gây vỡ hạt)
    lên dải 2.5 Mbps - 4.0 Mbps để video livestream sắc nét, không vỡ hình.
    """
    patch_aiortc_dtls()
    webrtc_cfg = CONFIG.get("webrtc", {}) or {}
    lo = int(min_bps or webrtc_cfg.get("video_min_bitrate_bps") or 2_500_000)
    mid = int(default_bps or webrtc_cfg.get("video_bitrate_bps") or 3_000_000)
    hi = int(max_bps or webrtc_cfg.get("video_max_bitrate_bps") or 4_000_000)
    mid = max(lo, min(hi, mid))
    try:
        import aiortc.codecs.vpx as _vpx
        import aiortc.codecs.h264 as _h264

        _vpx.MIN_BITRATE = lo
        _vpx.DEFAULT_BITRATE = mid
        _vpx.MAX_BITRATE = hi

        _h264.MIN_BITRATE = lo
        _h264.DEFAULT_BITRATE = max(mid, 3_500_000 if hi >= 3_500_000 else mid)
        _h264.MAX_BITRATE = hi
        logger.info(
            f"Đã cấu hình bitrate WebRTC aiortc (VP8/H264): min={lo//1000}kbps, default={mid//1000}kbps, max={hi//1000}kbps"
        )
    except Exception as exc:
        logger.warning(f"Không cấu hình được bitrate aiortc: {exc}")
    return lo, mid, hi


def _get_target_bounds() -> tuple[int, int]:
    webrtc_cfg = CONFIG.get("webrtc", {}) or {}
    env_w = os.getenv("WEBRTC_WIDTH", "").strip()
    env_h = os.getenv("WEBRTC_HEIGHT", "").strip()
    cfg_w = int(env_w) if env_w.isdigit() else int(webrtc_cfg.get("width") or 0)
    cfg_h = int(env_h) if env_h.isdigit() else int(webrtc_cfg.get("height") or 0)
    if cfg_w > 0 and cfg_h > 0:
        return max(256, min(1280, cfg_w)), max(256, min(1280, cfg_h))
    env_dim = os.getenv("CPU_MAX_DIM", "").strip()
    if env_dim.isdigit():
        d = max(320, min(1280, int(env_dim)))
        return d, d
    d = 960 if has_cuda() else 512
    return d, d


def _prepare_frame(frame: np.ndarray, max_dim: int | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    if max_dim is not None:
        max_w = max_h = int(max_dim)
    else:
        max_w, max_h = _get_target_bounds()
    scale = min(1.0, max_w / float(w), max_h / float(h))
    if scale < 1.0:
        w = int(round(w * scale))
        h = int(round(h * scale))
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    if (frame.shape[1], frame.shape[0]) != (w, h):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame)


class AvatarAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, sample_rate: int | None = None):
        super().__init__()
        webrtc_cfg = CONFIG.get("webrtc", {}) or {}
        self.sample_rate = int(sample_rate or webrtc_cfg.get("audio_sample_rate") or 48000)
        # 20ms/gói chuẩn Opus WebRTC (960 mẫu ở 48kHz)
        self.samples_per_frame = int(round(self.sample_rate * 0.02))
        self.window_sec = 0.40
        self.window_samples = int(round(self.sample_rate * self.window_sec))  # 19200 mẫu = 400ms @ 48kHz
        self.half_window_samples = self.window_samples // 2  # 9600 mẫu = 200ms
        # Lưu lịch sử 1.0 giây đã phát để hỗ trợ bù offset âm (tối đa -500ms) không bị mất mẫu
        self.history_samples = self.sample_rate
        self.silence_rms_threshold = float(webrtc_cfg.get("silence_rms_threshold", 0.008) or 0.008)

        self.queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=3000)
        self._history_48k = np.zeros(self.history_samples, dtype=np.int16)
        self.recent_48k = np.zeros(self.window_samples, dtype=np.int16)
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)

        self._pts = 0
        self.flush_id = 0  # tăng mỗi lần xóa hàng đợi, để luồng hình bỏ luôn các khung đã dựng cho tiếng cũ
        self.master_start: float | None = None
        self.webrtc_active = False
        self._last_recv_ts = 0.0
        self._was_speaking: bool = False
        self._silent_chunks_after_speech: int = 0

        # Trạng thái đồng bộ theo đồng hồ <audio> trình duyệt (chế độ fallback /video_feed)
        self._clock_pcm: np.ndarray | None = None
        self._clock_started_at: float = 0.0
        self._clock_offset_sec: float = 0.0
        self._clock_rate: float = 1.0
        self._clock_playing: bool = False
        self._active_until: float = 0.0

    def ensure_master_start(self) -> float:
        """Đồng hồ đơn điệu dùng chung giữa Audio Track và Video Track để PTS/DTS khóa tuyệt đối."""
        if self.master_start is None:
            self.master_start = time.perf_counter()
        return self.master_start

    def _push_recent(self, chunk: np.ndarray):
        n = len(chunk)
        if n <= 0:
            return
        if n >= self.history_samples:
            self._history_48k = chunk[-self.history_samples:].copy()
        else:
            self._history_48k[:-n] = self._history_48k[n:]
            self._history_48k[-n:] = chunk
        self.recent_48k = self._history_48k[-self.window_samples:].copy()

    def put_pcm(self, pcm_int16: np.ndarray):
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return
        for i in range(0, len(arr), self.samples_per_frame):
            chunk = arr[i : i + self.samples_per_frame]
            if len(chunk) < self.samples_per_frame:
                chunk = np.pad(chunk, (0, self.samples_per_frame - len(chunk)))
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self.queue.put_nowait(chunk)
            except asyncio.QueueFull:
                break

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
        if abs(predicted - float(offset_sec)) > 0.025:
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
        if cur_sec >= dur_sec + 0.06:
            self._clock_playing = False
            return False
        return True

    def has_active_audio(self) -> bool:
        """
        Có tiếng nói đang hoặc sắp phát không. Luồng video dựa vào đây để quyết định có chạy
        suy luận khẩu hình hay chỉ gửi ảnh tĩnh. Giữ thêm 0.3 giây sau tiếng cuối cho miệng khép hẳn.
        """
        if self.is_clock_playing or not self.queue.empty():
            self._active_until = time.perf_counter() + 0.3
            return True
        return time.perf_counter() < self._active_until

    def _is_center_active(self, window_48k: np.ndarray) -> bool:
        """Kiểm tra năng lượng RMS ngay tại tâm cửa sổ (±60ms quanh t_target) để khép miệng tức thì khi im lặng."""
        center = len(window_48k) // 2
        half_probe = int(round(self.sample_rate * 0.06))  # ±60ms = 120ms trung tâm
        probe = window_48k[max(0, center - half_probe) : min(len(window_48k), center + half_probe)]
        if probe.size == 0:
            return False
        rms = float(np.sqrt(np.mean((probe.astype(np.float32) / 32768.0) ** 2)))
        return rms >= self.silence_rms_threshold

    def get_clock_window(self, target_offset_sec: float = 0.0) -> tuple[np.ndarray, bool]:
        """Lấy cửa sổ đối xứng 400ms [t_target - 200ms, t_target + 200ms] quanh đúng vị trí phát hiện tại."""
        if not self.is_clock_playing or self._clock_pcm is None:
            return np.zeros(self.window_samples, dtype=np.int16), False

        cur_sec = self._clock_offset_sec + (time.perf_counter() - self._clock_started_at) * self._clock_rate
        center_idx = int(round((cur_sec + target_offset_sec) * self.sample_rate))
        start_idx = center_idx - self.half_window_samples
        end_idx = start_idx + self.window_samples
        pcm = self._clock_pcm
        n = pcm.size

        out = np.zeros(self.window_samples, dtype=np.int16)
        src_start = max(0, start_idx)
        src_end = min(n, end_idx)
        if src_end > src_start:
            dst_start = src_start - start_idx
            dst_end = dst_start + (src_end - src_start)
            out[dst_start:dst_end] = pcm[src_start:src_end]

        active = self._is_center_active(out)
        return out, active

    def get_window_for_video(
        self,
        consume: bool = False,
        n_chunks: int = 2,
        lead_sec: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        """
        Trả về cửa sổ âm thanh 400ms (19200 mẫu @ 48kHz -> 6400 mẫu @ 16kHz) ĐỐI XỨNG
        quanh t_target = playhead + lead_sec (tức [t_target - 200ms, t_target + 200ms]):
        - Quá khứ (< 0) lấy từ lịch sử đã phát (_history_48k)
        - Tương lai (>= 0) lấy từ hàng đợi (queue), phần vượt quá cuối câu tự động đệm 0 (im lặng)
          nên cửa sổ trượt hết câu mượt mà, không bị đứng hình hay mấp máy thừa khi hết câu.
        """
        if self._clock_pcm is not None and self.is_clock_playing:
            return self.get_clock_window(target_offset_sec=lead_sec)

        if consume and (time.perf_counter() - self._last_recv_ts > 0.5):
            steps = max(1, min(int(n_chunks), 8))
            for _ in range(steps):
                try:
                    c = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    c = np.zeros(self.samples_per_frame, dtype=np.int16)
                self.latest_chunk = c
                self._push_recent(c)

        center_rel = int(round(lead_sec * self.sample_rate))
        s_start = center_rel - self.half_window_samples
        s_end = s_start + self.window_samples

        out = np.zeros(self.window_samples, dtype=np.int16)

        # 1. Phần quá khứ (chỉ số < 0 tính từ playhead hiện tại) -> lấy từ _history_48k
        if s_start < 0:
            hist_lo = max(-self.history_samples, s_start)
            hist_hi = min(0, s_end)
            if hist_hi > hist_lo:
                src_lo = self.history_samples + hist_lo
                src_hi = self.history_samples + hist_hi
                dst_lo = hist_lo - s_start
                dst_hi = dst_lo + (hist_hi - hist_lo)
                out[dst_lo:dst_hi] = self._history_48k[src_lo:src_hi]

        # 2. Phần tương lai (chỉ số >= 0 tính từ playhead hiện tại) -> lấy từ queue (không tiêu thụ)
        if s_end > 0:
            need_chunks = (s_end + self.samples_per_frame - 1) // self.samples_per_frame
            q_items = list(self.queue._queue)[:need_chunks]
            if q_items:
                future = np.concatenate(q_items)
                fut_lo = max(0, s_start)
                fut_hi = min(future.size, s_end)
                if fut_hi > fut_lo:
                    dst_lo = fut_lo - s_start
                    dst_hi = dst_lo + (fut_hi - fut_lo)
                    out[dst_lo:dst_hi] = future[fut_lo:fut_hi]

        active = self._is_center_active(out)
        return out, active

    def clear(self):
        self.flush_id += 1
        self._clock_playing = False
        self._active_until = 0.0
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._history_48k[:] = 0
        self.recent_48k[:] = 0
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)

    async def recv(self):
        self.webrtc_active = True
        self._last_recv_ts = time.perf_counter()
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(0.02)
            return None

        try:
            master = self.ensure_master_start()
            now = time.perf_counter()
            target_time = master + (self._pts / float(self.sample_rate))
            wait = target_time - now
            if wait > 0:
                await asyncio.sleep(wait)
            elif wait < -0.25:
                # Nếu bị nghẽn kéo dài (>250ms), nhảy PTS về đúng thời gian thực để tránh trôi đồng hồ A/V
                self._pts = max(self._pts, int(round((now - master) * self.sample_rate)))

            try:
                chunk = self.queue.get_nowait()
                self._was_speaking = True
                self._silent_chunks_after_speech = 0
            except asyncio.QueueEmpty:
                chunk = np.zeros(self.samples_per_frame, dtype=np.int16)
                if self._was_speaking:
                    self._silent_chunks_after_speech += 1
                    # Sau 500ms (25 chunk x 20ms) im lặng sau lượt nói -> xóa sạch buffer lịch sử & căn lại PTS chống trôi nhịp 24/7
                    if self._silent_chunks_after_speech >= 25:
                        self._history_48k[:] = 0
                        self.recent_48k[:] = 0
                        self._was_speaking = False
                        self._silent_chunks_after_speech = 0
                        now_reset = time.perf_counter()
                        self._pts = max(self._pts, int(round((now_reset - master) * self.sample_rate)))

            self.latest_chunk = chunk
            self._push_recent(chunk)

            frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = self.sample_rate
            frame.pts = self._pts
            frame.dts = self._pts
            frame.time_base = Fraction(1, self.sample_rate)
            self._pts += self.samples_per_frame
            return frame
        except Exception as exc:
            logger.warning(f"AvatarAudioTrack.recv() lỗi tạm thời -> phát khung im lặng: {exc}")
            silent = np.zeros(self.samples_per_frame, dtype=np.int16)
            frame = AudioFrame.from_ndarray(silent.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = self.sample_rate
            frame.pts = self._pts
            frame.dts = self._pts
            frame.time_base = Fraction(1, self.sample_rate)
            self._pts += self.samples_per_frame
            return frame


class AvatarVideoTrack(VideoStreamTrack):
    kind = "video"

    def __init__(
        self,
        video_path: str,
        audio_track: AvatarAudioTrack | None = None,
        avatar_id: str = "chinh",
        model: str = "wav2lip",
        fps: int | None = None,
        avatar_instance: object | None = None,
    ):
        super().__init__()
        webrtc_cfg = CONFIG.get("webrtc", {}) or {}
        avatar_cfg = CONFIG.get("avatar", {}) or {}
        self.fps = max(1, int(fps or webrtc_cfg.get("video_fps") or avatar_cfg.get("fps") or 25))
        self.frame_interval = 1.0 / float(self.fps)

        self.video_path = video_path
        self.audio_track = audio_track
        self.avatar_id = avatar_id
        self.model_name = (model or "wav2lip").strip().lower()
        self.avatar = avatar_instance if avatar_instance is not None else create_avatar(
            model=self.model_name,
            avatar_id=avatar_id,
            video_path=video_path,
            fps=self.fps,
        )
        self._sent_first = False
        # Khởi tạo ước lượng thời gian suy luận sát thực tế (CPU vs GPU)
        if has_cuda():
            init_infer = {"ultralight": 0.025, "wav2lip": 0.035, "musetalk": 0.045}
        else:
            init_infer = {"ultralight": 0.140, "wav2lip": 0.090, "musetalk": 0.180}
        self._avg_infer_sec = init_infer.get(self.model_name, 0.080)
        self._next_frame_at: float | None = None
        self._last_pts: int = -1
        self._rec_writer: cv2.VideoWriter | None = None
        self._rec_path: str = ""
        self._batch_size = max(1, min(4, auto_batch_size(self.model_name, (CONFIG.get("avatar", {}) or {}).get("batch_size")))) if has_cuda() else 2
        self._prefetched_frames: list[np.ndarray] = []
        self._flush_id = 0
        self._last_step_ts: float = 0.0
        self._last_output_frame: np.ndarray | None = None
        self._idle_poster_frame: np.ndarray | None = None

    def start_recording(self, out_path: str) -> str:
        self.stop_recording()
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self._rec_path = out_path
        self._rec_writer = None  # Mở khi có kích thước khung hình đầu tiên
        return out_path

    def stop_recording(self) -> str:
        if self._rec_writer is not None:
            try:
                self._rec_writer.release()
            except Exception:
                pass
            self._rec_writer = None
        return self._rec_path

    def _write_record_frame(self, frame: np.ndarray):
        if not self._rec_path:
            return
        if self._rec_writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._rec_writer = cv2.VideoWriter(self._rec_path, fourcc, float(self.fps), (w, h))
        if self._rec_writer is not None and self._rec_writer.isOpened():
            self._rec_writer.write(frame)

    def get_effective_offset_sec(self) -> float:
        """
        Tổng độ dịch thời gian mục tiêu (giây) để lấy cửa sổ âm thanh khớp với thời điểm
        khung hình hoàn tất render & hiển thị:
          target_offset = thời gian suy luận trung bình + offset_ms cấu hình cho model.
        """
        avatar_id = str(getattr(self.avatar, "avatar_id", "") or "")
        offset_ms = get_model_offset_ms(self.model_name) + 40.0 * get_lip_offset_frames(self.model_name, avatar_id)
        lead = self._avg_infer_sec + (offset_ms / 1000.0)
        return max(-0.45, min(0.45, lead))

    def _grid_pts(self, elapsed: float) -> int:
        """PTS hình nằm đúng trên lưới 40ms (bằng 2 gói tiếng 20ms) của đồng hồ chung với luồng tiếng."""
        step = VIDEO_CLOCK_RATE // self.fps
        pts = max(int(round(elapsed * self.fps)) * step, self._last_pts + step if self._last_pts >= 0 else 0)
        self._last_pts = pts
        return pts

    def poster_frame(self) -> np.ndarray:
        """Ảnh tĩnh gốc (preview.jpg) gửi đi lúc không nói."""
        if self._idle_poster_frame is None:
            self._idle_poster_frame = _prepare_frame(self.avatar.get_poster_frame())
        return self._idle_poster_frame

    def next_synced_frame(self, consume_audio: bool = False, n_chunks: int = 2) -> np.ndarray:
        """Không chạy suy luận song song với bộ dựng .mp4: nếu nó đang bận thì giữ khung gần nhất."""
        from server.muxed_renderer import try_render_lock

        with try_render_lock() as got:
            if got:
                return self._next_synced_frame(consume_audio, n_chunks)
        if consume_audio and self.audio_track is not None:
            self.audio_track.get_window_for_video(consume=True, n_chunks=n_chunks)
        self._prefetched_frames.clear()
        return self._last_output_frame if self._last_output_frame is not None else self.poster_frame()

    def _next_synced_frame(self, consume_audio: bool = False, n_chunks: int = 2) -> np.ndarray:
        try:
            # Chống tua nhanh khi có nhiều lời gọi liên tiếp trong < 30ms ở trạng thái nghỉ (khóa chuẩn 25fps)
            now_step = time.perf_counter()
            flush_id = getattr(self.audio_track, "flush_id", 0)
            if flush_id != self._flush_id:
                self._flush_id = flush_id
                self._prefetched_frames.clear()
            if (
                self._last_output_frame is not None
                and not self._prefetched_frames
                and (now_step - self._last_step_ts) < (self.frame_interval * 0.75)
                and (self.audio_track is None or not self.audio_track.has_active_audio())
            ):
                return self._last_output_frame

            # Trả ngay khung hình đã render sẵn theo lô (batch_size=2 giúp tăng ~65% FPS trên CPU)
            if self._prefetched_frames:
                out = self._prefetched_frames.pop(0)
                self._last_step_ts = now_step
                self._last_output_frame = out
                if self._rec_path:
                    self._write_record_frame(out)
                return out

            t0 = time.perf_counter()
            if self.audio_track is not None:
                target_lead = self.get_effective_offset_sec()
                window, active_speech = self.audio_track.get_window_for_video(
                    consume=consume_audio,
                    n_chunks=n_chunks,
                    lead_sec=target_lead,
                )
                if not active_speech and self._prefetched_frames:
                    self._prefetched_frames.clear()
                # Khi đang nói và batch_size >= 2, gom 2 khung liên tiếp [t, t + 1/fps] suy luận 1 lượt
                if (
                    active_speech
                    and self._batch_size >= 2
                    and hasattr(self.avatar, "render_batch")
                ):
                    windows = [window]
                    for step in range(1, self._batch_size):
                        w_next, act_next = self.audio_track.get_window_for_video(
                            consume=False,
                            n_chunks=0,
                            lead_sec=target_lead + step * self.frame_interval,
                        )
                        if act_next:
                            windows.append(w_next)
                        else:
                            break
                    if len(windows) >= 2:
                        batch_frames = self.avatar.render_batch(windows)
                        elapsed_per = (time.perf_counter() - t0) / float(len(batch_frames))
                        self._avg_infer_sec = 0.85 * self._avg_infer_sec + 0.15 * min(0.25, elapsed_per)
                        prepared = [_prepare_frame(f) for f in batch_frames]
                        self._prefetched_frames.extend(prepared[1:])
                        out = prepared[0]
                        if self._rec_path:
                            self._write_record_frame(out)
                        return out
            else:
                window, active_speech = None, False

            if not active_speech and (self.audio_track is None or not self.audio_track.has_active_audio()):
                window = None  # hết lượt nói; các quãng nghỉ bên trong lời nói vẫn suy luận để miệng tự khép
            try:
                frame = self.avatar.get_frame(window, force_lip=active_speech)
            except TypeError:
                frame = self.avatar.get_frame(window)

            if active_speech:
                elapsed = time.perf_counter() - t0
                self._avg_infer_sec = 0.85 * self._avg_infer_sec + 0.15 * min(0.25, elapsed)

            out = _prepare_frame(frame)
            self._last_step_ts = time.perf_counter()
            self._last_output_frame = out
            if self._rec_path:
                self._write_record_frame(out)
            return out
        except Exception as exc:
            logger.warning(f"next_synced_frame() lỗi tạm thời -> trả khung gốc: {exc}")
            _, fallback = self.avatar.next_base_frame()
            return _prepare_frame(fallback)

    async def recv(self):
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(self.frame_interval)
            return None

        # Khóa đồng hồ Video Track vào đúng master_start của Audio Track (PTS/DTS cùng gốc thời gian)
        if self.audio_track is not None:
            master = self.audio_track.ensure_master_start()
        else:
            if not hasattr(self, "_fallback_master"):
                self._fallback_master = time.perf_counter()
            master = self._fallback_master

        # Khi idle (không có âm thanh nói & không quay hình), tạm dừng suy luận/mã hóa 25fps để giải phóng CPU
        if not self._rec_path and (self.audio_track is None or not self.audio_track.has_active_audio()):
            # Nghỉ: chỉ gửi ảnh tĩnh 4 khung/giây, thức dậy ngay khi có tiếng. Trong lúc dựng .mp4 thì gần như
            # dừng hẳn (1 khung mỗi 5 giây để kết nối không bị coi là chết), nhường CPU cho việc dựng.
            from server.muxed_renderer import is_rendering

            for tick in range(125):
                if tick >= 6 and not (is_rendering() and self._last_pts >= VIDEO_CLOCK_RATE):
                    break
                await asyncio.sleep(0.04)
                if self.audio_track is not None and self.audio_track.has_active_audio():
                    break
            self._last_output_frame = None
            self._next_frame_at = None
            elapsed = max(0.0, time.perf_counter() - master)
            pts = self._grid_pts(elapsed)
            video_frame = VideoFrame.from_ndarray(self.poster_frame(), format="bgr24")
            video_frame.pts = pts
            video_frame.dts = pts
            video_frame.time_base = VIDEO_TIME_BASE
            return video_frame

        now = time.perf_counter()
        if self._next_frame_at is None:
            self._next_frame_at = now
        wait = self._next_frame_at - now
        if wait > 0:
            await asyncio.sleep(wait)
        elif wait < -self.frame_interval * 2.0:
            # Nếu khung trước render lâu hơn 40ms, bắt kịp thời gian thực thay vì dồn trễ
            self._next_frame_at = time.perf_counter()
        self._next_frame_at += self.frame_interval

        try:
            frame = await asyncio.to_thread(self.next_synced_frame, False)
        except Exception as exc:
            logger.warning(f"AvatarVideoTrack.recv() lỗi tạm thời -> trả khung nền: {exc}")
            _, fallback = self.avatar.next_base_frame()
            frame = _prepare_frame(fallback)

        # Tính PTS/DTS từ đồng hồ thực chung với Audio Track -> triệt tiêu 100% trôi nhịp WebRTC
        elapsed = max(0.0, time.perf_counter() - master)
        pts = self._grid_pts(elapsed)

        if not self._sent_first:
            self._sent_first = True
            logger.info(
                f"Phát khung hình WebRTC đầu tiên ({self.avatar_id} / {self.model_name}, "
                f"{frame.shape[1]}x{frame.shape[0]} @ {self.fps}fps, offset={get_model_offset_ms(self.model_name):+.0f}ms)"
            )

        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.dts = pts
        video_frame.time_base = VIDEO_TIME_BASE
        return video_frame
