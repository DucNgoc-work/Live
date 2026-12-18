from registry import AVATAR_REGISTRY
import avatars.wav2lip_avatar  # noqa: F401 - kích hoạt đăng ký Wav2LipAvatar

def create_avatar(model: str, avatar_id: str, video_path: str):
    avatar_cls = AVATAR_REGISTRY.get(model)
    return avatar_cls(avatar_id=avatar_id, video_path=video_path)
