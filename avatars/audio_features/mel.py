import numpy as np
from avatars.audio_features.base_asr import BaseAudioFeature

class MelAudioFeature(BaseAudioFeature):
    def __init__(self, window_size: int = 8):
        super().__init__(window_size=window_size)

    def extract(self) -> np.ndarray:
        """Trả về vector đặc trưng phổ đơn giản từ cửa sổ âm thanh hiện tại."""
        if not self.buffer:
            return np.zeros(16, dtype=np.float32)
        samples = np.concatenate(list(self.buffer)).astype(np.float32) / 32768.0
        spectrum = np.abs(np.fft.rfft(samples))
        if len(spectrum) < 16:
            return np.pad(spectrum, (0, 16 - len(spectrum)))
        bins = np.array_split(spectrum, 16)
        return np.array([float(np.mean(b)) for b in bins], dtype=np.float32)
