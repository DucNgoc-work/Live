from registry import TTS_REGISTRY
import tts.edge  # noqa: F401 - kích hoạt đăng ký EdgeTTS

def create_tts(engine: str = "edge", voice: str = "vi-VN-HoaiMyNeural"):
    tts_cls = TTS_REGISTRY.get(engine)
    return tts_cls(voice=voice)
