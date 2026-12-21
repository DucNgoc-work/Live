import asyncio
import glob
import os
import time
from fractions import Fraction
import cv2
import numpy as np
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
    # Đảm bảo kích thước chẵn cho codec H264/VP8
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
        self.samples_per_frame = 960  # 20ms
        self.queue = asyncio.Queue()
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)
        self._pts = 0
        self._start = None

    def put_pcm(self, pcm_int16: np.ndarray):
        for i in range(0, len(pcm_int16), self.samples_per_frame):
            chunk = pcm_int16[i : i + self.samples_per_frame]
            if len(chunk) < self.samples_per_frame:
                chunk = np.pad(chunk, (0, self.samples_per_frame - len(chunk)))
            self.queue.put_nowait(chunk)

    def clear(self):
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.latest_chunk = np.zeros(self.samples_per_frame, dtype=np.int16)

    async def recv(self):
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
        frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
        frame.time_base = Fraction(1, self.sample_rate)
        self._pts += self.samples_per_frame
        return frame


class AvatarVideoTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, video_path: str, audio_track: AvatarAudioTrack | None = None):
        super().__init__()
        self.video_path = video_path
        self.audio_track = audio_track
        self.frames = []
        self.idx = 0
        self.step = 1
        self._sent_first = False

        # Ưu tiên nạp khung hình đã tách sẵn trong data/avatars/<id>/frames/
        avatar_dir = os.path.dirname(video_path) if video_path else ""
        frames_dir = os.path.join(avatar_dir, "frames")
        img_paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg"))) if os.path.isdir(frames_dir) else []

        if img_paths:
            for p in img_paths:
                img = cv2.imread(p)
                if img is not None:
                    self.frames.append(_prepare_frame(img))
            logger.info(f"AvatarVideoTrack nạp {len(self.frames)} khung hình từ {frames_dir}")
        elif video_path and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            while True:
                ret, f = cap.read()
                if not ret:
                    break
                self.frames.append(_prepare_frame(f))
            cap.release()
            logger.info(f"AvatarVideoTrack nạp {len(self.frames)} khung hình từ {video_path}")

        if not self.frames:
            logger.warning(f"Không tìm thấy khung hình nào cho {video_path}, dùng nền mặc định.")
            self.frames = [np.zeros((360, 640, 3), dtype=np.uint8)]

    async def recv(self):
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(0.04)
            return None

        pts, time_base = await self.next_timestamp()
        frame = self.frames[self.idx]

        # Lặp ping-pong mượt
        if len(self.frames) > 1:
            self.idx += self.step
            if self.idx >= len(self.frames) - 1:
                self.idx = len(self.frames) - 1
                self.step = -1
            elif self.idx <= 0:
                self.idx = 0
                self.step = 1

        if not self._sent_first:
            self._sent_first = True
            logger.info(f"Đã bắt đầu phát khung hình WebRTC đầu tiên ({frame.shape[1]}x{frame.shape[0]})")

        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame
