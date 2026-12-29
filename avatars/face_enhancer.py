"""
Bộ làm nét khuôn mặt / vùng miệng sau lip-sync (Y-Channel Unsharp Mask + tùy chọn GFPGAN trên GPU NVIDIA).
Cấu hình qua config.yaml:
  avatar.face_enhance: "none" | "auto" (GFPGAN khi có GPU + models/gfpgan/GFPGANv1.4.pth) | "gfpgan"
  avatar.mouth_only_enhance: true (chỉ chạy khôi phục trên vùng miệng/cằm để giữ ổn định >= 25 FPS)
hoặc biến môi trường FACE_ENHANCE.
"""
import os
import threading
import cv2
import numpy as np
import torch
from config import CONFIG
from utils.logger import get_logger

logger = get_logger("FaceEnhancer")

_INIT_DONE = False
_ENHANCER = None
_MODE = "none"

_PARSER_LOCK = threading.Lock()
_PARSER_INIT_DONE = False
_SHARED_FACE_PARSER = None


def get_shared_face_parser():
    """Singleton lazy BiSeNet FaceParsing (dùng chung cho Wav2Lip/Ultralight/MuseTalk trên CPU/GPU)."""
    global _PARSER_INIT_DONE, _SHARED_FACE_PARSER
    if not bool((CONFIG.get("avatar", {}) or {}).get("use_mouth_face_parsing", True)):
        return None
    if _PARSER_INIT_DONE:
        return _SHARED_FACE_PARSER
    with _PARSER_LOCK:
        if _PARSER_INIT_DONE:
            return _SHARED_FACE_PARSER
        _PARSER_INIT_DONE = True
        bisenet_pth = os.path.join("models", "face-parse-bisent", "79999_iter.pth")
        resnet_pth = os.path.join("models", "face-parse-bisent", "resnet18-5c106cde.pth")
        if not (os.path.isfile(bisenet_pth) and os.path.isfile(resnet_pth)):
            logger.info("Chưa có trọng số BiSeNet FaceParsing -> dùng mặt nạ elip môi-cằm gọn.")
            return None
        try:
            from avatars.musetalk.utils.face_parsing import FaceParsing

            _SHARED_FACE_PARSER = FaceParsing()
            logger.info("Đã nạp BiSeNet FaceParsing (mouth_chin dynamic mask, cache theo khung hình).")
        except Exception as exc:
            logger.warning(f"Không nạp được BiSeNet FaceParsing ({exc}) -> dùng mặt nạ elip môi-cằm.")
            _SHARED_FACE_PARSER = None
        return _SHARED_FACE_PARSER


def apply_lab_color_transfer(
    src_bgr: np.ndarray,
    dst_bgr: np.ndarray,
    ring_mask: np.ndarray,
) -> np.ndarray:
    """
    Khớp màu da & ánh sáng trong không gian CIE-LAB dựa CHỈ trên vành da quanh miệng (ring_mask),
    loại bỏ loang màu và bóng ma quanh môi mà không làm lệch sắc đỏ của môi hay màu trắng của răng.
    """
    if src_bgr is None or dst_bgr is None or ring_mask is None:
        return src_bgr
    if int(np.count_nonzero(ring_mask)) < 30:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = src_lab.copy()
    for c_idx in range(3):
        s_pix = src_lab[:, :, c_idx][ring_mask]
        d_pix = dst_lab[:, :, c_idx][ring_mask]
        s_mean = float(s_pix.mean())
        d_mean = float(d_pix.mean())
        s_std = float(s_pix.std())
        d_std = float(d_pix.std())
        scale = float(np.clip(d_std / (s_std + 1e-4), 0.78, 1.25))
        transferred = (src_lab[:, :, c_idx] - s_mean) * scale + d_mean
        if c_idx == 0:
            # Kênh độ sáng L: khớp 100% ánh sáng khung hình gốc
            out_lab[:, :, c_idx] = transferred
        else:
            # Kênh tông màu A/B: pha 85% để cân da tự nhiên nhưng giữ nguyên sắc son môi
            out_lab[:, :, c_idx] = 0.85 * transferred + 0.15 * src_lab[:, :, c_idx]
    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def enhance_mouth_roi_cv(
    img_bgr: np.ndarray,
    mouth_box: tuple[int, int, int, int] | None = None,
    strength: float = 0.45,
    threshold: float = 4.0,
    detail_weight: float = 0.18,
) -> np.ndarray:
    """
    Nâng cấp độ nét riêng vùng miệng (ROI Enhancement):
    - Chỉ xử lý trong ô vuông nhỏ mouth_box (không làm gắt vùng da má/mũi xung quanh).
    - cv2.detailEnhance nhẹ + Thresholded Y-Channel Unsharp Mask (chỉ làm nét cạnh răng/viền môi,
      không tạo nhiễu hạt trên vùng da phẳng và không gây viền sai màu).
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    if strength <= 0.0 and detail_weight <= 0.0:
        return img_bgr

    out = img_bgr.copy()
    h, w = out.shape[:2]
    if mouth_box is not None:
        my1, my2, mx1, mx2 = mouth_box
        my1 = max(0, min(h - 2, int(my1)))
        my2 = max(my1 + 2, min(h, int(my2)))
        mx1 = max(0, min(w - 2, int(mx1)))
        mx2 = max(mx1 + 2, min(w, int(mx2)))
    else:
        my1, my2, mx1, mx2 = 0, h, 0, w

    sub = out[my1:my2, mx1:mx2]
    if sub.shape[0] < 16 or sub.shape[1] < 16:
        return img_bgr

    if detail_weight > 0.0:
        try:
            det = cv2.detailEnhance(sub, sigma_s=6, sigma_r=0.08)
            sub = cv2.addWeighted(sub, 1.0 - float(detail_weight), det, float(detail_weight), 0)
        except Exception:
            pass

    if strength > 0.0:
        ycrcb = cv2.cvtColor(sub, cv2.COLOR_BGR2YCrCb)
        y_f = ycrcb[:, :, 0].astype(np.float32)
        blur = cv2.GaussianBlur(y_f, (0, 0), 1.0)
        diff = y_f - blur
        thr = max(1.0, float(threshold))
        edge_mask = np.clip((np.abs(diff) - thr) / thr, 0.0, 1.0)
        y_sharp = y_f + float(strength) * diff * edge_mask
        ycrcb[:, :, 0] = np.clip(y_sharp, 0.0, 255.0).astype(np.uint8)
        sub = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    out[my1:my2, mx1:mx2] = sub
    return out


def _get_requested_mode() -> str:
    env_mode = (os.getenv("FACE_ENHANCE") or "").strip().lower()
    if env_mode:
        return env_mode
    cfg_mode = (CONFIG.get("avatar", {}).get("face_enhance") or "none").strip().lower()
    return cfg_mode


def _is_mouth_only_enabled() -> bool:
    return bool(CONFIG.get("avatar", {}).get("mouth_only_enhance", True))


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

    if _MODE in ("", "none", "off", "false", "0", "unsharp"):
        return

    # Chế độ "auto" chỉ kích hoạt GFPGAN khi có GPU CUDA để giữ FPS live >= 25 FPS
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
            logger.info(
                f"Đã kích hoạt GFPGAN làm nét khuôn mặt ({weight_path}, mouth_only={_is_mouth_only_enabled()}) trên {str(device).upper()}"
            )
        except Exception as exc:
            logger.warning(f"Không nạp được GFPGAN ({exc}) -> dùng bộ làm nét Y-Unsharp nhanh.")
            _ENHANCER = None


def apply_unsharp_mask_fast(
    img_bgr: np.ndarray,
    strength: float = 0.40,
    sigma: float = 1.0,
    detail_strength: float = 0.0,
) -> np.ndarray:
    """
    Làm nét nhanh vùng miệng bằng OpenCV Unsharp Mask (cv2.GaussianBlur + cv2.addWeighted):
    mặc định hệ số 1.4 và -0.4 (strength=0.40), giữ nét rõ môi và răng mà không làm tụt FPS.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    if strength <= 0.0 and detail_strength <= 0.0:
        return img_bgr
    out = img_bgr
    if strength > 0.0:
        blur1 = cv2.GaussianBlur(out, (0, 0), sigma)
        out = cv2.addWeighted(out, 1.0 + float(strength), blur1, -float(strength), 0)
    if detail_strength > 0.0:
        blur2 = cv2.GaussianBlur(out, (0, 0), sigma * 2.0)
        out = cv2.addWeighted(out, 1.0 + float(detail_strength), blur2, -float(detail_strength), 0)
    return out


def apply_y_unsharp_mask(
    img_bgr: np.ndarray,
    strength: float = 0.45,
    sigma: float = 1.0,
    detail_strength: float = 0.0,
) -> np.ndarray:
    """
    Làm nét riêng kênh độ sáng Y (YCrCb Unsharp Mask):
    giữ nguyên sắc độ môi/da, làm sắc nét rõ đường viền môi và răng mà không gây viền sai màu (color halo).
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    if strength <= 0.0 and detail_strength <= 0.0:
        return img_bgr
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[:, :, 0].astype(np.float32)
    if strength > 0.0:
        blur1 = cv2.GaussianBlur(y_ch, (0, 0), sigma)
        y_ch = y_ch + float(strength) * (y_ch - blur1)
    if detail_strength > 0.0:
        blur2 = cv2.GaussianBlur(y_ch, (0, 0), sigma * 2.0)
        y_ch = y_ch + float(detail_strength) * (y_ch - blur2)
    ycrcb[:, :, 0] = np.clip(y_ch, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def enhance_face_roi(
    face_bgr: np.ndarray,
    mouth_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """
    Làm nét vùng mặt hoặc chỉ vùng crop miệng (BGR uint8) bằng GFPGAN nếu đã bật & sẵn sàng.
    Khi mouth_only_enhance=True và có mouth_box=(my1, my2, mx1, mx2), chỉ chạy GFPGAN trên vùng miệng
    để giảm tải GPU và giữ vững >= 25 FPS.
    """
    if not _INIT_DONE:
        _ensure_init()
    if _ENHANCER is None or face_bgr is None or face_bgr.size == 0:
        return face_bgr
    try:
        if _is_mouth_only_enabled() and mouth_box is not None:
            fh, fw = face_bgr.shape[:2]
            my1, my2, mx1, mx2 = mouth_box
            my1 = max(0, min(fh - 2, int(my1)))
            my2 = max(my1 + 2, min(fh, int(my2)))
            mx1 = max(0, min(fw - 2, int(mx1)))
            mx2 = max(mx1 + 2, min(fw, int(mx2)))
            sub = face_bgr[my1:my2, mx1:mx2]
            if sub.shape[0] >= 32 and sub.shape[1] >= 32:
                _, _, restored = _ENHANCER.enhance(
                    sub,
                    has_aligned=True,
                    only_center_face=True,
                    paste_back=True,
                    weight=0.55,
                )
                if restored is not None:
                    if restored.shape[:2] != sub.shape[:2]:
                        restored = cv2.resize(
                            restored,
                            (sub.shape[1], sub.shape[0]),
                            interpolation=cv2.INTER_LANCZOS4,
                        )
                    out = face_bgr.copy()
                    out[my1:my2, mx1:mx2] = restored
                    return out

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
