from collections import deque
import numpy as np
from utils.audio import pcm_rms_level

class BaseAudioFeature:
    def __init__(self, window_size: int = 8):
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)

    def push_audio(self, pcm_int16: np.ndarray):
        if pcm_int16 is not None and len(pcm_int16) > 0:
            self.buffer.append(pcm_int16)

    def clear(self):
        self.buffer.clear()

    def get_energy(self) -> float:
        if not self.buffer:
            return 0.0
        return pcm_rms_level(self.buffer[-1])
