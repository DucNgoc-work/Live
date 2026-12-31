from registry import AVATAR_REGISTRY
from utils.logger import get_logger
import avatars.wav2lip_avatar     # noqa: F401
import avatars.ultralight_avatar  # noqa: F401
import avatars.musetalk_avatar    # noqa: F401

logger = get_logger("Avatars")


def create_avatar(model: str = "wav2lip", avatar_id: str = "chinh", video_path: str | None = None):
    req_key = (model or "wav2lip").strip().lower()
    key = req_key
    if key not in AVATAR_REGISTRY.list_keys():
        logger.warning(f"[MODEL_SWITCH] Model '{req_key}' không tồn tại -> fallback về 'wav2lip'.")
        key = "wav2lip"
    avatar_cls = AVATAR_REGISTRY.get(key)
    avatar = avatar_cls(avatar_id=avatar_id, video_path=video_path)
    if not getattr(avatar, "ready", False):
        logger.warning(
            f"[MODEL_SWITCH] Avatar '{avatar_id}' / model '{key}' chưa sẵn sàng (thiếu trọng số) "
            f"-> đang chạy chế độ dự phòng audio-reactive."
        )
    return avatar
