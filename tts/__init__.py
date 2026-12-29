from registry import TTS_REGISTRY
import tts.edge  # noqa: F401 - kích hoạt đăng ký EdgeTTS
import tts.xtts  # noqa: F401 - kích hoạt đăng ký XTTSTTS
import tts.sovits  # noqa: F401 - kích hoạt đăng ký SoVITSTTS


def create_tts(engine: str = "xtts", voice: str = ""):
    tts_cls = TTS_REGISTRY.get(engine)
    return tts_cls(voice=voice)


try:
    if "edge" in TTS_REGISTRY._items and "edgetts" not in TTS_REGISTRY._items:
        TTS_REGISTRY._items["edgetts"] = TTS_REGISTRY._items["edge"]
    if "xtts" in TTS_REGISTRY._items:
        for _alias in ("vieneu", "clone"):
            TTS_REGISTRY._items.setdefault(_alias, TTS_REGISTRY._items["xtts"])
except Exception:
    pass
