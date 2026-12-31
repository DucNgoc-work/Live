import os
import torch
from registry import AVATAR_REGISTRY
from utils.device import has_cuda as _has_cuda
from utils.logger import get_logger

_logger = get_logger("AvatarFactory")
_UL_VALIDATION_CACHE: dict[tuple[str, float, int], tuple[bool, str]] = {}


def _find_ultralight_ckpt(avatar_id: str) -> str | None:
    """Chỉ kiểm tra checkpoint riêng của đúng avatar_id hoặc model dùng chung models/ultralight.pth."""
    candidates = [
        os.path.join("data", "avatars", avatar_id, "ultralight.pth"),
        os.path.join("models", "ultralight", f"{avatar_id}.pth"),
        os.path.join("models", "ultralight", avatar_id, "ultralight.pth"),
        os.path.join("models", "ultralight.pth"),
    ]
    return next((p for p in candidates if os.path.isfile(p)), None)


def _validate_ultralight_ckpt(ckpt_path: str) -> tuple[bool, str]:
    """Xác thực strict=True checkpoint Ultralight (có cache theo mtime + size để API nhanh <1ms)."""
    try:
        st = os.stat(ckpt_path)
        key = (os.path.abspath(ckpt_path), float(st.st_mtime), int(st.st_size))
        if key in _UL_VALIDATION_CACHE:
            return _UL_VALIDATION_CACHE[key]

        from avatars.ultralight.unet import Model as UltralightUNet

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        epochs = None
        if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
            epochs = raw.get("epochs")
            state = raw["state_dict"]
        elif isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
            epochs = raw.get("epochs")
            state = raw["model"]
        elif isinstance(raw, dict):
            state = raw
        else:
            res = (False, "Trọng số không hợp lệ")
            _UL_VALIDATION_CACHE[key] = res
            return res

        clean = {k.replace("module.", ""): v for k, v in state.items()}
        net = UltralightUNet(6, mode="hubert")
        net.load_state_dict(clean, strict=True)
        if epochs is not None and int(epochs) < 30:
            res = (True, f"Bản thử nghiệm {int(epochs)} epoch")
        else:
            res = (True, "")
        _UL_VALIDATION_CACHE[key] = res
        return res
    except Exception as exc:
        _logger.warning(f"Checkpoint Ultralight không hợp lệ ({ckpt_path}): {exc}")
        return (False, "Trọng số không hợp lệ")


def _has_ultralight_weights(avatar_id: str) -> bool:
    if not os.path.isdir(os.path.join("models", "hubert-large-ls960-ft")):
        return False
    ckpt = _find_ultralight_ckpt(avatar_id)
    if not ckpt:
        return False
    ok, _ = _validate_ultralight_ckpt(ckpt)
    return ok


def _has_wav2lip_weights() -> bool:
    return any(
        os.path.isfile(p)
        for p in (
            os.path.join("models", "wav2lip256.pth"),
            os.path.join("models", "wav2lip", "wav2lip256.pth"),
            os.path.join("models", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip.pth"),
            os.path.join("models", "wav2lip", "wav2lip.pth"),
        )
    )


def _has_musetalk_weights() -> bool:
    unet_v15 = os.path.join("models", "musetalk", "musetalkV15", "unet.pth")
    unet_v10 = os.path.join("models", "musetalk", "musetalk", "pytorch_model.bin")
    vae_ok = (
        os.path.isfile(os.path.join("models", "sd-vae-ft-mse", "diffusion_pytorch_model.bin"))
        or os.path.isfile(os.path.join("models", "sd-vae-ft-mse", "diffusion_pytorch_model.safetensors"))
    )
    whisper_ok = (
        os.path.isfile(os.path.join("models", "whisper", "pytorch_model.bin"))
        or os.path.isfile(os.path.join("models", "whisper", "model.safetensors"))
    )
    return (os.path.isfile(unet_v15) or os.path.isfile(unet_v10)) and vae_ok and whisper_ok


def get_available_models(avatar_id: str, include_gpu: bool = True) -> dict:
    """Trả về trạng thái trung thực của đúng 3 kiến trúc: wav2lip, ultralight, musetalk (label sạch không ngoặc)."""
    try:
        from server.model_weights import get_cpu_model_info
        return get_cpu_model_info(avatar_id)
    except Exception:
        w2l_ok = _has_wav2lip_weights()
        hubert_ok = os.path.isdir(os.path.join("models", "hubert-large-ls960-ft"))
        ul_ckpt = _find_ultralight_ckpt(avatar_id) if hubert_ok else None
        if ul_ckpt:
            ul_ok, ul_hint = _validate_ultralight_ckpt(ul_ckpt)
        else:
            ul_ok, ul_hint = False, ("Chưa có file trọng số ultralight.pth" if hubert_ok else "Thiếu HuBERT")
        mt_weights = _has_musetalk_weights()
        has_cuda = _has_cuda()
        mt_ok = mt_weights and has_cuda
        return {
            "wav2lip": {
                "key": "wav2lip",
                "available": w2l_ok,
                "status": "ready" if w2l_ok else "missing_weights",
                "label": "Wav2Lip",
                "hint": "" if w2l_ok else "Chưa có file trọng số models/wav2lip.pth",
            },
            "ultralight": {
                "key": "ultralight",
                "available": ul_ok,
                "status": "ready" if ul_ok else "missing_weights",
                "label": "Ultralight",
                "hint": ul_hint,
                "checkpoint": ul_ckpt.replace("\\", "/") if ul_ckpt else "",
            },
            "musetalk": {
                "key": "musetalk",
                "available": mt_ok,
                "status": "ready" if mt_ok else ("gpu_required" if mt_weights else "missing_weights"),
                "label": "MuseTalk",
                "hint": "" if mt_ok else ("Cần GPU CUDA để chạy MuseTalk" if mt_weights else "Chưa đủ trọng số MuseTalk"),
            },
        }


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
        raise ValueError(f"Nhân vật '{avatar_id}' chưa có trọng số ultralight.pth hợp lệ. Hãy chọn Wav2Lip.")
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
