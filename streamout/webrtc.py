import asyncio
import os
import time
from fractions import Fraction
import cv2
import numpy as np

try:
    from av import VideoFrame, AudioFrame
    from aiortc import VideoStreamTrack, MediaStreamTrack
    HAS_WEBRTC_MEDIA = True
except Exception:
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


class AvatarAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.sample_rate = 48000
        self.samples_per_frame = 960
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
    def __init__(self, video_path: str, audio_track: AvatarAudioTrack | None = None):
        super().__init__()
        self.video_path = video_path
        self.audio_track = audio_track
        self.cap = cv2.VideoCapture(video_path) if video_path and os.path.exists(video_path) else None

    async def recv(self):
        if not HAS_WEBRTC_MEDIA:
            await asyncio.sleep(0.04)
            return None
        pts, time_base = await self.next_timestamp()
        frame = None
        if self.cap is not None and self.cap.isOpened():
            ret, f = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, f = self.cap.read()
            if ret:
                frame = f
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

    def stop(self):
        super().stop()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
