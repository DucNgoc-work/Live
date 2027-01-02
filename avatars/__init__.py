from registry import AVATAR_REGISTRY
from utils.device import has_cuda as _has_cuda


def _has_ultralight_weights(avatar_id: str) -> bool:
    from server.model_weights import ultralight_summary

    info = ultralight_summary(avatar_id)
    return bool(info["weight_path"]) and not info["error"]


def _has_wav2lip_weights() -> bool:
    from avatars.wav2lip.models import find_weight

    return find_weight("models") is not None


def _has_musetalk_weights() -> bool:
    from avatars.musetalk.weights import find_weights

    return not find_weights()["missing"]


def get_available_models(avatar_id: str, include_gpu: bool = True) -> dict:
    """Trả về trạng thái trung thực của đúng 3 kiến trúc: wav2lip, ultralight, musetalk (label sạch không ngoặc)."""
    from server.model_weights import get_cpu_model_info

    return get_cpu_model_info(avatar_id)


def create_avatar(
    model: str = "wav2lip",
    avatar_id: str = "minhthu",
    video_path: str | None = None,
    fps: int | None = None,
    strict: bool = True,
):
    """Tạo avatar đúng model được yêu cầu. Thiếu điều kiện thì báo lỗi, KHÔNG tự đổi sang model khác."""
    key = (model or "wav2lip").strip().lower()
    if key not in ("wav2lip", "ultralight", "musetalk"):
        raise ValueError(f"Model '{key}' không hợp lệ (chỉ có wav2lip, ultralight, musetalk).")
    if key == "musetalk" and not _has_cuda():
        raise ValueError("MuseTalk cần GPU CUDA, máy này đang chạy CPU. Hãy chọn Wav2Lip.")
    if key == "ultralight" and not _has_ultralight_weights(avatar_id):
        raise ValueError(f"Nhân vật '{avatar_id}' chưa có trọng số data/avatars/{avatar_id}/ultralight/ultralight.pth hợp lệ. Hãy chọn Wav2Lip.")
    if key == "musetalk" and not _has_musetalk_weights():
        raise ValueError("Chưa đủ trọng số MuseTalk (unet.pth / VAE / Whisper).")
    try:
        avatar_cls = AVATAR_REGISTRY.get(key)
    except Exception as exc:
        raise ValueError(f"Model '{key}' chưa nạp được trên máy này: {exc}") from exc
    kwargs = {"avatar_id": avatar_id, "video_path": video_path}
    if fps is not None:
        kwargs["fps"] = int(fps)
    av = avatar_cls(**kwargs)
    if strict and getattr(av, "unet" if key == "musetalk" else "model", None) is None:
        raise ValueError(f"Không nạp được trọng số cho model '{key}' (xem log để biết chi tiết).")
    return av
