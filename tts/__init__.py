from registry import TTS_REGISTRY
import tts.edge  # noqa: F401 - kích hoạt đăng ký EdgeTTS
import tts.xtts  # noqa: F401 - kích hoạt đăng ký XTTSTTS
import tts.sovits  # noqa: F401 - kích hoạt đăng ký SoVITSTTS


def create_tts(engine: str = "edge", voice: str = "vi-VN-HoaiMyNeural"):
    tts_cls = TTS_REGISTRY.get(engine)
    return tts_cls(voice=voice)


try:
    if "edge" in TTS_REGISTRY._items and "edgetts" not in TTS_REGISTRY._items:
        TTS_REGISTRY._items["edgetts"] = TTS_REGISTRY._items["edge"]
except Exception:
    pass
