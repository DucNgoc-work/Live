import os
import torch
from registry import AVATAR_REGISTRY
from utils.logger import get_logger
import avatars.wav2lip_avatar     # noqa: F401
import avatars.ultralight_avatar  # noqa: F401

# Chỉ nạp MuseTalk khi có GPU CUDA để chế độ CPU không bị chậm/chặn khởi động
if torch.cuda.is_available():
    try:
        import avatars.musetalk_avatar  # noqa: F401
    except Exception:
        pass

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
            res = (False, "Ultralight (trọng số lỗi)")
            _UL_VALIDATION_CACHE[key] = res
            return res

        clean = {k.replace("module.", ""): v for k, v in state.items()}
        net = UltralightUNet(6, mode="hubert")
        net.load_state_dict(clean, strict=True)
        if epochs is not None and int(epochs) < 30:
            res = (True, f"Ultralight (thử nghiệm {int(epochs)} epoch)")
        else:
            res = (True, "Ultralight")
        _UL_VALIDATION_CACHE[key] = res
        return res
    except Exception as exc:
        _logger.warning(f"Checkpoint Ultralight không hợp lệ ({ckpt_path}): {exc}")
        return (False, "Ultralight (trọng số lỗi)")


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
            os.path.join("models", "wav2lip.pth"),
            os.path.join("models", "wav2lip", "wav2lip.pth"),
        )
    )


def _has_wav2lip_gan_weights() -> bool:
    return any(
        os.path.isfile(p)
        for p in (
            os.path.join("models", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip", "wav2lip_gan.pth"),
        )
    )


def _has_musetalk_weights() -> bool:
    unet_v15 = os.path.join("models", "musetalk", "musetalkV15", "unet.pth")
    vae_bin = os.path.join("models", "sd-vae-ft-mse", "diffusion_pytorch_model.bin")
    whisper_ok = os.path.isdir(os.path.join("models", "whisper"))
    return os.path.isfile(unet_v15) and os.path.isfile(vae_bin) and whisper_ok


def get_available_models(avatar_id: str, include_gpu: bool = False) -> dict:
    """Trả về trạng thái trung thực (strict=True) của các model CPU (tạm ẩn MuseTalk khi không truyền include_gpu=True)."""
    try:
        from server.model_weights import get_cpu_model_info
        out = get_cpu_model_info(avatar_id)
    except Exception:
        w2l_ok = _has_wav2lip_weights()
        gan_ok = _has_wav2lip_gan_weights()
        hubert_ok = os.path.isdir(os.path.join("models", "hubert-large-ls960-ft"))
        ul_ckpt = _find_ultralight_ckpt(avatar_id) if hubert_ok else None
        if ul_ckpt:
            ul_ok, ul_label = _validate_ultralight_ckpt(ul_ckpt)
        else:
            ul_ok, ul_label = False, ("Ultralight (chưa có trọng số)" if hubert_ok else "Ultralight (thiếu HuBERT)")
        out = {
            "wav2lip": {
                "key": "wav2lip",
                "available": w2l_ok,
                "status": "ready" if w2l_ok else "missing_weights",
                "label": "Wav2Lip" if w2l_ok else "Wav2Lip (chưa có trọng số)",
            },
            "wav2lip_gan": {
                "key": "wav2lip_gan",
                "available": gan_ok,
                "status": "ready" if gan_ok else "missing_weights",
                "label": "Wav2Lip GAN" if gan_ok else "Wav2Lip GAN (chưa có trọng số)",
            },
            "ultralight": {
                "key": "ultralight",
                "available": ul_ok,
                "status": "ready" if ul_ok else "missing_weights",
                "label": ul_label,
                "checkpoint": ul_ckpt.replace("\\", "/") if ul_ckpt else "",
            },
        }

    if include_gpu:
        mt_weights = _has_musetalk_weights()
        has_cuda = bool(torch.cuda.is_available())
        mt_ok = mt_weights and has_cuda
        out["musetalk"] = {
            "key": "musetalk",
            "available": mt_ok,
            "status": "ready" if mt_ok else "gpu_required",
            "label": "MuseTalk" if mt_ok else ("MuseTalk (cần GPU)" if mt_weights else "MuseTalk (chưa có trọng số)"),
        }
    return out


def create_avatar(
    model: str = "wav2lip",
    avatar_id: str = "minhthu",
    video_path: str | None = None,
    fps: int | None = None,
    strict: bool = False,
):
    key = (model or "wav2lip").strip().lower()
    if key == "wav2lip_gan":
        if not _has_wav2lip_gan_weights():
            if strict:
                raise ValueError("Chưa có file trọng số models/wav2lip_gan.pth.")
            _logger.warning("Chưa có models/wav2lip_gan.pth -> dùng Wav2Lip (models/wav2lip.pth).")
            key = "wav2lip"
        else:
            from avatars.wav2lip_avatar import Wav2LipAvatar
            av = Wav2LipAvatar(avatar_id=avatar_id, video_path=video_path, fps=int(fps or 25), model_name="wav2lip_gan")
            if strict and getattr(av, "model", None) is None:
                raise ValueError("Không thể nạp models/wav2lip_gan.pth (strict=True).")
            return av

    if key == "musetalk" and not torch.cuda.is_available():
        if strict:
            raise ValueError("MuseTalk yêu cầu GPU CUDA, tạm ẩn trên chế độ CPU.")
        _logger.warning("MuseTalk cần GPU CUDA -> chuyển sang Wav2Lip trên CPU.")
        key = "wav2lip"

    if key == "ultralight" and not _has_ultralight_weights(avatar_id):
        if strict:
            raise ValueError(f"Nhân vật '{avatar_id}' chưa có checkpoint ultralight.pth hợp lệ.")
        if _has_wav2lip_weights():
            _logger.warning(
                f"Nhân vật '{avatar_id}' chưa có checkpoint ultralight.pth hợp lệ -> dùng Wav2Lip (models/wav2lip.pth) để ghép khẩu hình thật 25fps!"
            )
            key = "wav2lip"

    if key not in AVATAR_REGISTRY.list_keys():
        if strict:
            raise ValueError(f"Model '{key}' chưa được đăng ký.")
        key = "wav2lip"

    avatar_cls = AVATAR_REGISTRY.get(key)
    if fps is not None:
        av = avatar_cls(avatar_id=avatar_id, video_path=video_path, fps=int(fps))
    else:
        av = avatar_cls(avatar_id=avatar_id, video_path=video_path)
    if strict and getattr(av, "model", None) is None:
        raise ValueError(f"Không thể nạp trọng số cho model '{key}' (strict=True).")
    return av
