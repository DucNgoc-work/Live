from registry import AVATAR_REGISTRY
import avatars.wav2lip_avatar     # noqa: F401
import avatars.ultralight_avatar  # noqa: F401
import avatars.musetalk_avatar    # noqa: F401


def create_avatar(model: str = "wav2lip", avatar_id: str = "chinh", video_path: str | None = None):
    key = (model or "wav2lip").strip().lower()
    if key not in AVATAR_REGISTRY.list_keys():
        key = "wav2lip"
    avatar_cls = AVATAR_REGISTRY.get(key)
    return avatar_cls(avatar_id=avatar_id, video_path=video_path)
