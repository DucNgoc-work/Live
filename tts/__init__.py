from registry import TTS_REGISTRY
import tts.edge  # noqa: F401 - kích hoạt đăng ký EdgeTTS

def create_tts(engine: str = "edge", voice: str = "vi-VN-HoaiMyNeural"):
    tts_cls = TTS_REGISTRY.get(engine)
    return tts_cls(voice=voice)

try:
    from registry import TTS_REGISTRY
    if "edge" in TTS_REGISTRY._items and "edgetts" not in TTS_REGISTRY._items:
        TTS_REGISTRY._items["edgetts"] = TTS_REGISTRY._items["edge"]
except Exception:
    pass
