import queue
from typing import List, Optional, Tuple

import numpy as np


class BaseASR:
    def __init__(self, fps: int = 25, sample_rate: int = 16000, batch_size: int = 16):
        self.fps = fps
        self.sample_rate = sample_rate
        self.batch_size = batch_size
        self.chunk = int(sample_rate / 50)
        self.input_queue: queue.Queue = queue.Queue()
        self.output_queue: queue.Queue = queue.Queue()
        self.frames: List[np.ndarray] = []
        self.feat_queue: queue.Queue = queue.Queue(maxsize=32)

    def put_audio_frame(self, audio_chunk: np.ndarray, eventpoint: Optional[dict] = None) -> None:
        self.input_queue.put((np.asarray(audio_chunk, dtype=np.float32), eventpoint))

    def put_pcm_stream(self, pcm: np.ndarray) -> None:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        idx = 0
        while idx < len(pcm):
            chunk = pcm[idx:idx + self.chunk]
            if len(chunk) < self.chunk:
                chunk = np.pad(chunk, (0, self.chunk - len(chunk)), mode="constant")
            self.put_audio_frame(chunk)
            idx += self.chunk

    def get_audio_frame(self) -> Tuple[np.ndarray, int, Optional[dict]]:
        try:
            frame, eventpoint = self.input_queue.get_nowait()
            return frame, 0, eventpoint
        except queue.Empty:
            return np.zeros(self.chunk, dtype=np.float32), 1, None

    def flush_talk(self) -> None:
        for q in (self.input_queue, self.output_queue, self.feat_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        self.frames.clear()

    def get_next_feat(self):
        return self.feat_queue.get()

    def run_step(self) -> None:
        raise NotImplementedError
