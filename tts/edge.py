import edge_tts
import numpy as np
from registry import TTS_REGISTRY
from tts.base_tts import BaseTTS
from utils.audio import decode_audio_to_pcm
from utils.logger import get_logger

logger = get_logger("EdgeTTS")

@TTS_REGISTRY.register("edge")
class EdgeTTS(BaseTTS):
    def __init__(self, voice: str = "vi-VN-HoaiMyNeural"):
        super().__init__(voice=voice)

    async def synthesize_pcm(self, text: str, target_rate: int = 48000) -> np.ndarray:
        text = text.strip()
        if not text:
            return np.zeros(0, dtype=np.int16)

        communicate = edge_tts.Communicate(text, self.voice)
        audio_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes.extend(chunk["data"])

        if not audio_bytes:
            logger.warning("EdgeTTS không trả về dữ liệu âm thanh.")
            return np.zeros(0, dtype=np.int16)

        return decode_audio_to_pcm(bytes(audio_bytes), fmt="mp3", target_rate=target_rate)
