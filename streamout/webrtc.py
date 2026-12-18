import asyncio
import time
from fractions import Fraction
import numpy as np
from av import VideoFrame, AudioFrame
from aiortc import VideoStreamTrack, MediaStreamTrack
from registry import STREAM_REGISTRY
from streamout.base_output import BaseStreamOutput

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
    def __init__(self, avatar, audio_track: AvatarAudioTrack):
        super().__init__()
        self.avatar = avatar
        self.audio_track = audio_track

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        frame = self.avatar.render_frame(self.audio_track.latest_chunk)
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

@STREAM_REGISTRY.register("webrtc")
class WebRTCOutput(BaseStreamOutput):
    def __init__(self, avatar):
        self.audio_track = AvatarAudioTrack()
        self.video_track = AvatarVideoTrack(avatar, self.audio_track)

    async def start(self):
        return self.video_track, self.audio_track

    async def stop(self):
        self.audio_track.clear()
