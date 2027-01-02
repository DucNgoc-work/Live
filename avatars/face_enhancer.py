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
from utils.device import has_cuda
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
    color_strength: float = 0.60,
) -> np.ndarray:
    """
    Khớp màu da & ánh sáng nhẹ trong không gian CIE-LAB dựa CHỈ trên vành da quanh miệng (ring_mask),
    loại bỏ loang màu và bóng ma quanh môi mà không làm nhạt tương phản môi/răng.
    """
    if src_bgr is None or dst_bgr is None or ring_mask is None:
        return src_bgr
    # Bỏ hốc miệng, chân răng và bóng dưới môi (L* < 45 trên thang 100): chúng kéo da cằm tối và xỉn đi
    dark = 45.0 * 2.55
    cs = max(0.0, min(1.0, float(color_strength)))
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring_mask = ring_mask & (src_lab[:, :, 0] >= dark) & (dst_lab[:, :, 0] >= dark)
    if int(np.count_nonzero(ring_mask)) < 30:
        return src_bgr
    out_lab = src_lab.copy()
    for c_idx in range(3):
        s_pix = src_lab[:, :, c_idx][ring_mask]
        d_pix = dst_lab[:, :, c_idx][ring_mask]
        s_mean = float(s_pix.mean())
        d_mean = float(d_pix.mean())
        s_std = float(s_pix.std())
        d_std = float(d_pix.std())
        scale = float(np.clip(d_std / (s_std + 1e-4), 0.85, 1.15))
        transferred = (src_lab[:, :, c_idx] - s_mean) * scale + d_mean
        w = cs if c_idx == 0 else max(0.0, cs - 0.05)
        out_lab[:, :, c_idx] = w * transferred + (1.0 - w) * src_lab[:, :, c_idx]
    out_lab = np.rint(np.clip(out_lab, 0.0, 255.0)).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def match_local_skin(
    pred_bgr: np.ndarray, roi_bgr: np.ndarray, lip_mask: np.ndarray, scale: float, luma: float = 0.5, chroma: float = 0.9,
    face: np.ndarray | None = None,
) -> np.ndarray:
    """
    Khử mảng da xám/tím quanh khóe miệng. apply_lab_color_transfer chỉ dời màu đều cho cả vùng, còn sai lệch của
    Wav2Lip khác nhau từng chỗ. Ở đây lấy hiệu màu (gốc - model) trên phần DA mà cả hai ảnh đều là da, làm mờ rộng
    (trung bình có trọng số) thành bản đồ hiệu chỉnh mượt, rồi chỉ cộng vào da, không đụng môi, răng, hốc miệng.
    """
    h, w = pred_bgr.shape[:2]
    small = (max(8, w // 3), max(8, h // 3))
    p = cv2.cvtColor(cv2.resize(pred_bgr, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(cv2.resize(roi_bgr, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    lips = cv2.dilate(cv2.resize(lip_mask, small, interpolation=cv2.INTER_AREA), np.ones((3, 3), np.uint8))
    ref = lips < 0.05
    if int(np.count_nonzero(ref)) < 30:
        return pred_bgr
    skin = np.median(r[ref], axis=0)
    spread_l = max(12.0, 1.5 * float(r[:, :, 0][ref].std()))

    def skin_weight(img: np.ndarray, a_tol: float) -> np.ndarray:
        # Môi đỏ hơn da (a cao), hốc miệng tối hơn, răng sáng và nhạt hơn
        red = np.clip((skin[1] + a_tol - img[:, :, 1]) / 4.0, 0.0, 1.0)
        dark = np.clip((img[:, :, 0] - (skin[0] - 3.0 * spread_l)) / spread_l, 0.0, 1.0)
        return red * dark

    base = np.where(ref, 1.0, 0.0).astype(np.float32) * skin_weight(r, 10.0) * skin_weight(p, 8.0)
    if face is not None:  # chỉ học màu từ da trên mặt, không lấy phông nền sau viền má; bỏ vệt sáng ven mặt kẻo loang thành đốm ở khóe miệng
        base *= cv2.resize(face, small, interpolation=cv2.INTER_AREA) > 0.4
        base *= np.clip((skin[0] + 2.5 * spread_l - r[:, :, 0]) / spread_l, 0.0, 1.0)
    sig = max(3.0, 5.0 * float(scale) / 3.0)
    den = cv2.GaussianBlur(base, (0, 0), sig) + 0.02 * cv2.GaussianBlur(base, (0, 0), 3.0 * sig) + 1e-4
    delta = (r - p) * base[:, :, None]
    corr = (cv2.GaussianBlur(delta, (0, 0), sig) + 0.02 * cv2.GaussianBlur(delta, (0, 0), 3.0 * sig)) / den[:, :, None]
    corr[:, :, 1:] = np.clip(corr[:, :, 1:], -9.0, 9.0)  # lệch hơn mức này là môi/răng lọt vào mẫu, không phải da
    corr = np.clip(corr, -30.0, 30.0) * cv2.GaussianBlur(skin_weight(p, 8.0), (0, 0), 1.0)[:, :, None]
    corr *= np.array([luma, chroma, chroma], dtype=np.float32)
    lab = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) + cv2.resize(corr, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(np.rint(np.clip(lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2BGR)


def suppress_mouth_purple(
    img_bgr: np.ndarray, skin_mask: np.ndarray | None = None, mouth_zone: np.ndarray | None = None,
    lip_ba: float = 0.55,
) -> np.ndarray:
    """
    Wav2Lip hay sinh màu tím/xanh ở răng và khoang miệng. Môi luôn ngả vàng-đỏ gần với màu da (kênh b của LAB),
    nên chỗ nào có b thấp hơn hẳn da quanh miệng thì kéo b lên và giảm sắc hồng: răng về trắng ngà,
    khoang miệng về nâu sẫm. Ngưỡng lấy theo da từng người vì ánh đèn vàng làm cả khuôn mặt lệch màu.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_ch, b_ch = lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    skin_b = float(np.median(b_ch[skin_mask])) if skin_mask is not None and np.count_nonzero(skin_mask) > 30 else 14.0
    hi = float(np.clip(0.50 * skin_b, 6.0, 13.0))
    w = np.clip((hi - b_ch) / (0.7 * hi), 0.0, 1.0)
    w = cv2.GaussianBlur(w, (0, 0), 1.5)
    # Răng ám vàng xanh: sắc đỏ thấp hẳn so với da mà sắc vàng vẫn cao bằng da
    skin_a = float(np.median(a_ch[skin_mask])) if skin_mask is not None and np.count_nonzero(skin_mask) > 30 else 12.0
    tooth = np.clip((0.75 * skin_a - a_ch) / max(2.0, 0.35 * skin_a), 0.0, 1.0)
    if mouth_zone is not None:
        tooth = tooth * mouth_zone  # râu và nếp khóe miệng cũng ít sắc đỏ, không được coi là răng
    tooth = cv2.GaussianBlur(tooth, (0, 0), 1.5)
    b_ch = b_ch * (1.0 - tooth) + np.minimum(b_ch, 0.5 * skin_b) * tooth
    a_ch = a_ch * (1.0 - tooth) + np.maximum(a_ch, 4.0) * tooth
    # Răng: trắng ngà. Hốc miệng: nâu đỏ sẫm, nâng nhẹ độ sáng vì model hay cho ra đen kịt.
    dark = np.clip((75.0 - lab[:, :, 0]) / 35.0, 0.0, 1.0)
    target_a = np.minimum(a_ch, 5.0) * (1.0 - dark) + 12.0 * dark
    target_b = 0.75 * hi * (1.0 - dark) + 9.0 * dark
    a_new = np.maximum(a_ch * (1.0 - w) + target_a * w, 2.0)  # không để ngả xanh lá
    b_new = b_ch * (1.0 - w) + target_b * w
    lab[:, :, 1] = 128.0 + a_new
    lab[:, :, 2] = 128.0 + np.maximum(b_new, np.maximum(lip_ba * a_new, 0.35 * skin_b))  # viền tím ở khóe môi: môi thật luôn có sắc vàng đi kèm sắc đỏ
    lab[:, :, 0] += 0.3 * w * np.maximum(0.0, 62.0 - lab[:, :, 0])
    return cv2.cvtColor(np.rint(np.clip(lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _lip_weight(lab: np.ndarray, skin_a: float) -> np.ndarray:
    """Trọng số môi: đỏ hơn hẳn da và không phải hốc miệng tối."""
    red = np.clip((lab[:, :, 1] - 128.0 - skin_a - 3.0) / 5.0, 0.0, 1.0)
    return red * np.clip((lab[:, :, 0] - 55.0) / 25.0, 0.0, 1.0)


def lip_color_stats(img_bgr: np.ndarray, zone: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(màu LAB trung vị của môi, sắc đỏ của da quanh đó); None nếu không đủ điểm môi."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    around = zone < 0.05
    if np.count_nonzero(around) < 30:
        return None
    skin_a = float(np.median(lab[:, :, 1][around])) - 128.0
    pick = (_lip_weight(lab, skin_a) > 0.5) & (zone > 0.5)
    if np.count_nonzero(pick) < 25:
        return None
    return np.median(lab[pick], axis=0), skin_a


def shift_lip_color(img_bgr: np.ndarray, zone: np.ndarray, delta: np.ndarray, skin_a: float) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    w = cv2.GaussianBlur(_lip_weight(lab, skin_a) * np.clip(zone * 1.5, 0.0, 1.0), (0, 0), 1.2)
    lab += delta[None, None, :] * w[:, :, None]
    return cv2.cvtColor(np.rint(np.clip(lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2BGR)


def face_only_weight(roi_bgr: np.ndarray, pred_bgr: np.ndarray, cheek: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """
    1 ở chỗ cả khung gốc lẫn ảnh model đều là da, 0 ở tóc, cổ áo, phông nền. Mặt nạ phủ xuống hàm cần bước này để
    không in viền cằm mờ của model đè lên tóc. keep = vùng miệng, luôn giữ.
    """
    h, w = roi_bgr.shape[:2]
    small = (max(8, w // 2), max(8, h // 2))
    r = cv2.cvtColor(cv2.resize(roi_bgr, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    p = cv2.cvtColor(cv2.resize(pred_bgr, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    ck = cv2.resize(cheek.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST) > 0
    if np.count_nonzero(ck) < 20:
        return np.ones((h, w), np.float32)
    ref = np.median(r[ck], axis=0)
    out = np.ones(r.shape[:2], np.float32)
    for im in (r, p):
        light = np.clip((im[:, :, 0] / max(1.0, ref[0]) - 0.38) / 0.14, 0.0, 1.0)
        warm = np.clip(((im[:, :, 2] - 128.0) / max(4.0, ref[2] - 128.0) - 0.28) / 0.17, 0.0, 1.0)
        out = np.minimum(out, light * warm)
    k = max(3, (w // 60) | 1)
    out = np.maximum(cv2.erode(out, np.ones((k, k), np.uint8)), cv2.resize(keep, small, interpolation=cv2.INTER_AREA))
    out = cv2.GaussianBlur(out, (0, 0), max(1.0, w / 110.0))
    return np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)


def restore_skin_texture(
    pred_bgr: np.ndarray, roi_bgr: np.ndarray, lip_mask: np.ndarray, scale: float, amount: float = 0.85
) -> np.ndarray:
    """
    Cộng chi tiết tần số cao (vân da) của khung gốc vào phần DA của ảnh model tạo ra.
    Bỏ qua vùng môi/răng gốc (nới rộng) để không in lại viền miệng cũ lên khẩu hình mới.
    """
    sigma = float(np.clip(0.8 * scale, 1.2, 3.5))
    k = max(5, int(round(sigma * 5)) | 1)
    lips = cv2.dilate(lip_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    skin = 1.0 - cv2.GaussianBlur(np.clip(lips * 2.0, 0.0, 1.0), (0, 0), sigma)
    roi_f = roi_bgr.astype(np.float32)
    detail = np.clip(roi_f - cv2.GaussianBlur(roi_f, (0, 0), sigma), -14.0, 14.0)
    out = pred_bgr.astype(np.float32) + detail * (amount * skin)[:, :, None]
    return np.rint(np.clip(out, 0.0, 255.0)).astype(np.uint8)


def enhance_mouth_roi_cv(
    img_bgr: np.ndarray,
    mouth_box: tuple[int, int, int, int] | None = None,
    strength: float = 0.45,
    threshold: float = 4.0,
    detail_weight: float = 0.18,
    sigma: float = 1.0,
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
        blur = cv2.GaussianBlur(y_f, (0, 0), max(0.5, float(sigma)))
        diff = y_f - blur
        thr = max(1.0, float(threshold))
        edge_mask = np.clip((np.abs(diff) - thr) / thr, 0.0, 1.0)
        y_sharp = y_f + float(strength) * diff * edge_mask
        ycrcb[:, :, 0] = np.rint(np.clip(y_sharp, 0.0, 255.0)).astype(np.uint8)
        sub = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    out[my1:my2, mx1:mx2] = sub
    return out


def _get_requested_mode() -> str:
    env_mode = (os.getenv("FACE_ENHANCE") or "").strip().lower()
    if env_mode:
        return env_mode
    cfg_mode = (CONFIG.get("avatar", {}).get("face_enhance") or "none").strip().lower()
    return cfg_mode


def enhancer_cache_name() -> str:
    """Tên bộ làm nét đang thật sự dùng, để đưa vào khóa cache video."""
    mode = _get_requested_mode()
    if mode in ("", "none", "off", "false", "0"):
        return "none"
    weights = _find_gfpgan_weights()
    return f"{mode}:{os.path.basename(weights) if weights else 'missing'}"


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
    if _MODE == "auto" and not has_cuda():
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

            device = torch.device("cuda" if has_cuda() else "cpu")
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
    ycrcb[:, :, 0] = np.rint(np.clip(y_ch, 0.0, 255.0)).astype(np.uint8)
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
