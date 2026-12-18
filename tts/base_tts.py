from abc import ABC, abstractmethod
import numpy as np

class BaseTTS(ABC):
    def __init__(self, voice: str = ""):
        self.voice = voice

    @abstractmethod
    async def synthesize_pcm(self, text: str, target_rate: int = 48000) -> np.ndarray:
        """Chuyển văn bản thành mảng âm thanh PCM int16 mono."""
        pass
