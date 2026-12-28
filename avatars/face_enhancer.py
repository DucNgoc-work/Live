"""
Bộ làm nét khuôn mặt tùy chọn sau lip-sync (GFPGAN trên GPU NVIDIA).
Cấu hình qua config.yaml -> avatar.face_enhance ("none" | "auto" | "gfpgan")
hoặc biến môi trường FACE_ENHANCE.

Mặc định "none" để đảm bảo FPS cao nhất trên CPU/GPU tầm trung;
khi có GPU NVIDIA + cài gfpgan + tải models/gfpgan/GFPGANv1.4.pth,
đặt face_enhance: "gfpgan" (hoặc "auto") để khử mờ hoàn toàn vùng miệng 96x96 của Wav2Lip.
"""
import os
import numpy as np
import torch
from config import CONFIG
from utils.logger import get_logger

logger = get_logger("FaceEnhancer")

_INIT_DONE = False
_ENHANCER = None
_MODE = "none"


def _get_requested_mode() -> str:
    env_mode = (os.getenv("FACE_ENHANCE") or "").strip().lower()
    if env_mode:
        return env_mode
    cfg_mode = (CONFIG.get("avatar", {}).get("face_enhance") or "none").strip().lower()
    return cfg_mode


def _find_gfpgan_weights() -> str | None:
    candidates = [
        os.path.join("models", "gfpgan", "GFPGANv1.4.pth"),
        os.path.join("models", "gfpgan", "GFPGANv1.3.pth"),
        os.path.join("models", "GFPGANv1.4.pth"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _ensure_init():
    global _INIT_DONE, _ENHANCER, _MODE
    if _INIT_DONE:
        return
    _INIT_DONE = True
    _MODE = _get_requested_mode()

    if _MODE in ("", "none", "off", "false", "0"):
        return

    # Chế độ "auto" chỉ kích hoạt GFPGAN khi có GPU CUDA để giữ FPS live ổn định
    if _MODE == "auto" and not torch.cuda.is_available():
        return

    if _MODE in ("auto", "gfpgan"):
        weight_path = _find_gfpgan_weights()
        if not weight_path:
            if _MODE == "gfpgan":
                logger.warning(
                    "Chưa có models/gfpgan/GFPGANv1.4.pth -> bỏ qua GFPGAN, dùng bộ làm nét Y-Unsharp nhanh."
                )
            return
        try:
            from gfpgan import GFPGANer  # type: ignore

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _ENHANCER = GFPGANer(
                model_path=weight_path,
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
                device=device,
            )
            logger.info(f"Đã kích hoạt GFPGAN làm nét khuôn mặt ({weight_path}) trên {str(device).upper()}")
        except Exception as exc:
            logger.warning(f"Không nạp được GFPGAN ({exc}) -> dùng bộ làm nét Y-Unsharp nhanh.")
            _ENHANCER = None


def enhance_face_roi(face_bgr: np.ndarray) -> np.ndarray:
    """Làm nét vùng mặt cắt (BGR uint8) bằng GFPGAN nếu đã bật & sẵn sàng; ngược lại trả nguyên bản."""
    if not _INIT_DONE:
        _ensure_init()
    if _ENHANCER is None:
        return face_bgr
    try:
        _, _, restored = _ENHANCER.enhance(
            face_bgr,
            has_aligned=False,
            only_center_face=True,
            paste_back=True,
            weight=0.5,
        )
        if restored is not None and restored.shape[:2] == face_bgr.shape[:2]:
            return restored
    except Exception:
        pass
    return face_bgr
