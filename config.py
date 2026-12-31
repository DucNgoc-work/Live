import os
import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

CONFIG_PATH = os.getenv("CONFIG_PATH", "config.yaml")

def load_config(path: str = CONFIG_PATH) -> dict:
    if not os.path.exists(path):
        return {
            "server": {"host": "0.0.0.0", "port": 8030, "transport": "webrtc"},
            "avatar": {"default_id": "phuongloan", "model": "wav2lip", "batch_size": 2, "fps": 25, "img_size": 256},
            "tts": {"engine": "edgetts", "voice": "vi-VN-HoaiMyNeural", "ref_text": ""},
            "stream": {"push_url": "", "virtualcam": False},
        }
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

CFG = load_config()

if "CFG" not in globals():
    CFG = load_config()
CONFIG = CFG

CONFIG.setdefault("project", {"name": "LiveTalking"})


def get_model_offset_ms(model_name: str) -> float:
    """
    Trả về tổng độ trễ bù khẩu hình (ms) cho model chỉ định:
      webrtc.audio_video_offset_ms + avatar.audio_video_offset_ms + avatar.model_offsets_ms[model]
    Hỗ trợ ghi đè nhanh qua biến môi trường:
      AUDIO_VIDEO_OFFSET_MS, ULTRALIGHT_OFFSET_MS, MUSETALK_OFFSET_MS, WAV2LIP_OFFSET_MS.
    """
    key = (model_name or "wav2lip").strip().lower()
    webrtc_cfg = CONFIG.get("webrtc", {}) or {}
    avatar_cfg = CONFIG.get("avatar", {}) or {}
    model_offsets = avatar_cfg.get("model_offsets_ms", {}) or {}

    base_offset = float(webrtc_cfg.get("audio_video_offset_ms", 0.0) or 0.0)
    base_offset += float(avatar_cfg.get("audio_video_offset_ms", 0.0) or 0.0)
    if os.getenv("AUDIO_VIDEO_OFFSET_MS") is not None:
        try:
            base_offset = float(os.getenv("AUDIO_VIDEO_OFFSET_MS", "0"))
        except ValueError:
            pass

    model_offset = float(model_offsets.get(key, 0.0) or 0.0)
    env_model_key = f"{key.upper()}_OFFSET_MS"
    if os.getenv(env_model_key) is not None:
        try:
            model_offset = float(os.getenv(env_model_key, "0"))
        except ValueError:
            pass

    return base_offset + model_offset


def get_audio_lip_offset_frames(avatar_id: str = "") -> int:
    """
    Trả về độ dịch tinh khẩu hình theo số frame (-3 đến +3 @ 25fps):
      Dương (+) => lấy âm thanh sớm hơn (khi miệng trễ hơn tiếng)
      Âm    (-) => lấy âm thanh lùi lại (khi miệng sớm hơn tiếng)
    Có avatar_id thì cộng thêm audio_lip_offset_frames của nhân vật trong data/avatar_profiles.json.
    Cấu hình qua biến môi trường AUDIO_LIP_OFFSET_FRAMES hoặc config.yaml (avatar.audio_lip_offset_frames).
    """
    raw = os.getenv("AUDIO_LIP_OFFSET_FRAMES")
    if raw is None or str(raw).strip() == "":
        raw = (CONFIG.get("avatar", {}) or {}).get("audio_lip_offset_frames", 0)
    try:
        val = int(round(float(raw)))
    except Exception:
        val = 0
    if avatar_id:
        from utils.avatar_profiles import get_profile

        val += int(get_profile(avatar_id)["audio_lip_offset_frames"])
    return max(-3, min(3, val))


def get_gesture_speed() -> float:
    """
    Trả về tốc độ cử chỉ đầu/vai của khung hình nền (1.0 = chuẩn 25fps tự nhiên, giới hạn 0.5..1.5).
    Ghi đè qua biến môi trường GESTURE_SPEED hoặc config.yaml (avatar.gesture_speed).
    """
    raw = os.getenv("GESTURE_SPEED")
    if raw is None or str(raw).strip() == "":
        raw = (CONFIG.get("avatar", {}) or {}).get("gesture_speed", 1.0)
    try:
        val = float(raw)
    except Exception:
        val = 1.0
    return max(0.5, min(1.5, val))


def set_model_offset_ms(model_name: str | None = None, offset_ms: float = 0.0) -> float:
    """Cập nhật động offset_ms trong RAM để căn chỉnh khẩu hình trực tiếp không cần restart."""
    val = max(-500.0, min(500.0, float(offset_ms)))
    if not model_name or model_name.strip().lower() in ("global", "all", "webrtc"):
        CONFIG.setdefault("webrtc", {})["audio_video_offset_ms"] = val
        return val
    key = model_name.strip().lower()
    CONFIG.setdefault("avatar", {}).setdefault("model_offsets_ms", {})[key] = val
    return val
