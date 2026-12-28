import asyncio
import time
from fractions import Fraction
import cv2
import numpy as np
from avatars import create_avatar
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

    def __init__(self):
        super().__init__()
        self.sample_rate = 48000
        self.samples_per_frame = 960
        self.queue = asyncio.Queue()
        self.recent_48k = np.zeros(19200, dtype=np.int16)
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)
        self._pts = 0
        self._start = None
        self.webrtc_active = False
        self._last_recv_ts = 0.0
        self._clock_pcm: np.ndarray | None = None
        self._clock_started_at: float = 0.0
        self._clock_offset_sec: float = 0.0
        self._clock_rate: float = 1.0
        self._clock_playing: bool = False

    def _push_recent(self, chunk: np.ndarray):
        n = len(chunk)
        if n >= len(self.recent_48k):
            self.recent_48k = chunk[-len(self.recent_48k):].copy()
        else:
            self.recent_48k = np.concatenate([self.recent_48k[n:], chunk])

    def put_pcm(self, pcm_int16: np.ndarray):
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        for i in range(0, len(arr), self.samples_per_frame):
            chunk = arr[i : i + self.samples_per_frame]
            if len(chunk) < self.samples_per_frame:
                chunk = np.pad(chunk, (0, self.samples_per_frame - len(chunk)))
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

    def get_clock_window(self, lead_sec: float = 0.08) -> tuple[np.ndarray, bool]:
        if not self.is_clock_playing or self._clock_pcm is None:
            return np.zeros(19200, dtype=np.int16), False

        # Căn tâm cửa sổ mel 200ms ([end - 200ms, end]) đúng thời điểm khung hình hiển thị trên màn hình (cur_sec + lead_sec)
        cur_sec = self._clock_offset_sec + (time.perf_counter() - self._clock_started_at) * self._clock_rate
        end_idx = int((cur_sec + lead_sec + 0.10) * self.sample_rate)
        start_idx = end_idx - 19200
        pcm = self._clock_pcm
        n = pcm.size

        out = np.zeros(19200, dtype=np.int16)
        src_start = max(0, start_idx)
        src_end = min(n, end_idx)
        if src_end > src_start:
            dst_start = src_start - start_idx
            dst_end = dst_start + (src_end - src_start)
            out[dst_start:dst_end] = pcm[src_start:src_end]
        return out, True

    def get_window_for_video(self, consume: bool = False, n_chunks: int = 2, lead_sec: float = 0.08) -> tuple[np.ndarray, bool]:
        if self._clock_pcm is not None and self.is_clock_playing:
            return self.get_clock_window(lead_sec=lead_sec)

        if consume and (time.time() - getattr(self, '_last_recv_ts', 0.0) > 0.5):
            steps = max(1, min(int(n_chunks), 8))
            for _ in range(steps):
                try:
                    c = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    c = np.zeros(self.samples_per_frame, dtype=np.int16)
                self.latest_chunk = c
                self._push_recent(c)
        ahead_chunks = max(5, min(14, int(round((lead_sec + 0.10) / 0.02))))
        q_items = list(self.queue._queue)[:ahead_chunks]
        if q_items:
            ahead = np.concatenate(q_items)
            n = len(ahead)
            if n >= len(self.recent_48k):
                return ahead[-len(self.recent_48k):].copy(), True
            return np.concatenate([self.recent_48k[n:], ahead]), True
        return self.recent_48k.copy(), False

    def clear(self):
        self._clock_playing = False
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.recent_48k[:] = 0
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)

    async def recv(self):
        self.webrtc_active = True
        self._last_recv_ts = time.time()
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(0.02)
            return None
        if self._start is None:
            self._start = time.time()
        else:
            wait = self._start + (self._pts / self.sample_rate) - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
        try:
            chunk = self.queue.get_nowait()
        except asyncio.QueueEmpty:
            chunk = np.zeros(self.samples_per_frame, dtype=np.int16)
        self.latest_chunk = chunk
        self._push_recent(chunk)
        frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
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
    ):
        super().__init__()
        self.video_path = video_path
        self.audio_track = audio_track
        self.avatar_id = avatar_id
        self.model_name = model
        self.avatar = create_avatar(model=model, avatar_id=avatar_id, video_path=video_path)
        self._sent_first = False
        self._avg_infer_sec = 0.065

    def next_synced_frame(self, consume_audio: bool = False, n_chunks: int = 2) -> np.ndarray:
        t0 = time.perf_counter()
        if self.audio_track is not None:
            lead = max(0.02, min(0.16, self._avg_infer_sec + 0.015))
            window, active_speech = self.audio_track.get_window_for_video(
                consume=consume_audio, n_chunks=n_chunks, lead_sec=lead
            )
        else:
            window, active_speech = None, False
        try:
            frame = self.avatar.get_frame(window, force_lip=active_speech)
        except TypeError:
            frame = self.avatar.get_frame(window)
        if active_speech:
            elapsed = time.perf_counter() - t0
            self._avg_infer_sec = 0.8 * self._avg_infer_sec + 0.2 * min(0.15, elapsed)
        return _prepare_frame(frame)

    async def recv(self):
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(0.04)
            return None
        pts, time_base = await self.next_timestamp()
        frame = await asyncio.to_thread(self.next_synced_frame, False)
        if not self._sent_first:
            self._sent_first = True
            logger.info(f"Phát khung hình WebRTC đầu tiên ({self.avatar_id} / {self.model_name}, {frame.shape[1]}x{frame.shape[0]})")
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame
