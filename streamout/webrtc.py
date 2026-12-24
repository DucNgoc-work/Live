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


def _prepare_frame(frame: np.ndarray, max_w: int = 640) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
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

    def _push_recent(self, chunk: np.ndarray):
        n = len(chunk)
        if n >= len(self.recent_48k):
            self.recent_48k = chunk[-len(self.recent_48k):].copy()
        else:
            self.recent_48k = np.concatenate([self.recent_48k[n:], chunk])

    def put_pcm(self, pcm_int16: np.ndarray):
        for i in range(0, len(pcm_int16), self.samples_per_frame):
            chunk = pcm_int16[i : i + self.samples_per_frame]
            if len(chunk) < self.samples_per_frame:
                chunk = np.pad(chunk, (0, self.samples_per_frame - len(chunk)))
            self.queue.put_nowait(chunk)

    def get_window_for_video(self, consume: bool = False) -> np.ndarray:
        if consume and (time.time() - getattr(self, '_last_recv_ts', 0.0) > 0.5):
            for _ in range(2):
                try:
                    c = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    c = np.zeros(self.samples_per_frame, dtype=np.int16)
                self.latest_chunk = c
                self._push_recent(c)
        # Nhìn trước ~100ms (5 gói 20ms) từ hàng đợi để bù độ trễ suy luận + mã hóa video WebRTC
        q_items = list(self.queue._queue)[:5]
        if q_items:
            ahead = np.concatenate(q_items)
            n = len(ahead)
            if n >= len(self.recent_48k):
                return ahead[-len(self.recent_48k):].copy()
            return np.concatenate([self.recent_48k[n:], ahead])
        return self.recent_48k.copy()

    def clear(self):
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

    def next_synced_frame(self, consume_audio: bool = False) -> np.ndarray:
        window = self.audio_track.get_window_for_video(consume=consume_audio) if self.audio_track is not None else None
        frame = self.avatar.get_frame(window)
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
