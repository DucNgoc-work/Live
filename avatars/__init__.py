import os
from registry import AVATAR_REGISTRY
from utils.logger import get_logger
import avatars.wav2lip_avatar     # noqa: F401
import avatars.ultralight_avatar  # noqa: F401
import avatars.musetalk_avatar    # noqa: F401

_logger = get_logger("AvatarFactory")


def _has_ultralight_weights(avatar_id: str) -> bool:
    hubert_ok = os.path.isdir(os.path.join("models", "hubert-large-ls960-ft"))
    if not hubert_ok:
        return False
    candidates = [
        os.path.join("data", "avatars", avatar_id, "ultralight.pth"),
        os.path.join("models", "ultralight", f"{avatar_id}.pth"),
        os.path.join("models", "ultralight", avatar_id, "ultralight.pth"),
        os.path.join("models", "ultralight.pth"),
        os.path.join("data", "avatars", "tam", "ultralight.pth"),
    ]
    return any(os.path.isfile(p) for p in candidates)


def _has_wav2lip_weights() -> bool:
    return any(
        os.path.isfile(p)
        for p in (
            os.path.join("models", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip.pth"),
            os.path.join("models", "wav2lip", "wav2lip.pth"),
        )
    )


def create_avatar(
    model: str = "ultralight",
    avatar_id: str = "minhthu",
    video_path: str | None = None,
    fps: int | None = None,
):
    key = (model or "ultralight").strip().lower()
    if key not in AVATAR_REGISTRY.list_keys():
        key = "ultralight"
    # Khóa cứng đúng model được yêu cầu (TUYỆT ĐỐI không tự ý chuyển ngược ultralight -> wav2lip)
    if key == "ultralight" and not _has_ultralight_weights(avatar_id):
        _logger.warning(
            f"Ultralight chưa tìm thấy checkpoint cho '{avatar_id}' (hay base data/avatars/tam/ultralight.pth)."
        )
    avatar_cls = AVATAR_REGISTRY.get(key)
    if fps is not None:
        return avatar_cls(avatar_id=avatar_id, video_path=video_path, fps=int(fps))
    return avatar_cls(avatar_id=avatar_id, video_path=video_path)
