import os
import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger("FaceEnhancer")


def match_skin_lab(
    pred_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    skin_mask_u8: np.ndarray | None = None,
    strength: float = 0.65,
    target_patch: np.ndarray | None = None,
    return_small: bool = False,
):
    """Cân bằng tông màu/độ tương phản LAB (mean/std matching) chỉ trên vùng da quanh miệng.
    Thống kê trên thumbnail 40x40 và áp dụng bằng LUT 256-mức nên chỉ tốn <1ms/khung."""
    alpha = float(np.clip(strength, 0.0, 1.0))
    dst = target_patch if target_patch is not None else pred_bgr
    if alpha <= 0.001 or pred_bgr is None or ref_bgr is None or pred_bgr.size == 0 or ref_bgr.size == 0:
        return (dst, pred_bgr) if return_small else dst
    if pred_bgr.shape[:2] != ref_bgr.shape[:2]:
        return (dst, pred_bgr) if return_small else dst

    if skin_mask_u8 is not None and skin_mask_u8.size > 0 and max(skin_mask_u8.shape[:2]) <= 64:
        gh, gw = skin_mask_u8.shape[:2]
        m = skin_mask_u8
    else:
        gh, gw = 40, 40
        m = cv2.resize(skin_mask_u8, (gw, gh), interpolation=cv2.INTER_NEAREST) if (skin_mask_u8 is not None and skin_mask_u8.size > 0) else None

    p_small = pred_bgr if pred_bgr.shape[:2] == (gh, gw) else cv2.resize(pred_bgr, (gw, gh), interpolation=cv2.INTER_AREA)
    r_small = ref_bgr if ref_bgr.shape[:2] == (gh, gw) else cv2.resize(ref_bgr, (gw, gh), interpolation=cv2.INTER_AREA)
    p_lab_s = cv2.cvtColor(p_small, cv2.COLOR_BGR2LAB)
    r_lab_s = cv2.cvtColor(r_small, cv2.COLOR_BGR2LAB)

    valid = None
    if m is not None:
        cand = m > 64
        if int(cand.sum()) >= 32:
            valid = cand

    p_vals = (p_lab_s[valid] if valid is not None else p_lab_s.reshape(-1, 3)).astype(np.float32)
    r_vals = (r_lab_s[valid] if valid is not None else r_lab_s.reshape(-1, 3)).astype(np.float32)

    p_mean = p_vals.mean(axis=0)
    r_mean = r_vals.mean(axis=0)

    # Giữ nguyên kênh A/B (màu đỏ tự nhiên của môi và độ trắng răng), chỉ dịch nhẹ kênh sáng L ±8 * 0.40
    delta_l = float(np.clip(r_mean[0] - p_mean[0], -8.0, 8.0)) * (0.40 * alpha)
    vals = np.arange(256, dtype=np.float32)
    lut_l = np.clip(vals + delta_l + 0.5, 0.0, 255.0).astype(np.uint8)
    lut_id = np.arange(256, dtype=np.uint8)
    lut = np.stack([lut_l, lut_id, lut_id], axis=1)[:, None, :]  # (256, 1, 3)

    dst_out = cv2.cvtColor(cv2.LUT(cv2.cvtColor(dst, cv2.COLOR_BGR2LAB), lut), cv2.COLOR_LAB2BGR)
    if return_small:
        p_matched_s = cv2.cvtColor(cv2.LUT(p_lab_s, lut), cv2.COLOR_LAB2BGR)
        return dst_out, p_matched_s
    return dst_out


class FaceEnhancer:
    """Optional GPU face enhancer (GFPGAN / CodeFormer) with safe fallback to unsharp mask."""

    def __init__(self, device: str = "cpu", mode: str = "auto", weight: float = 0.65, mouth_only: bool = True):
        self.device = device
        env_mode = os.getenv("AVATAR_FACE_ENHANCE", "").strip().lower()
        self.mode = (env_mode or mode or "auto").strip().lower()
        self.weight = float(np.clip(weight if weight is not None else 0.65, 0.0, 1.0))
        self.mouth_only = bool(mouth_only)
        self.backend = "y_clahe_unsharp"
        self._ort_session = None
        self._ort_input_name = None
        self._ort_has_weight = False
        self._gfpganer = None
        self._clahe_cache: dict[float, object] = {}
        self._err_logged = False
        self._init_backend()

    def _init_backend(self):
        if self.mode in ("off", "none"):
            self.backend = "off"
            logger.info("FaceEnhancer: đã tắt theo cấu hình (mode=off).")
            return
        if self.mode == "unsharp":
            self.backend = "y_clahe_unsharp"
            logger.info("FaceEnhancer: dùng bộ tăng nét đa tầng Y-CLAHE + Unsharp Mask (mouth_only, INTER_LANCZOS4).")
            return
        if self.device != "cuda":
            self.backend = "y_clahe_unsharp"
            logger.info("FaceEnhancer: không có GPU CUDA -> dùng Y-CLAHE + Unsharp Mask (mouth_only, INTER_LANCZOS4).")
            return

        # 1. Try ONNX Runtime GPU (GFPGAN / CodeFormer)
        candidates = []
        if self.mode in ("auto", "gfpgan"):
            candidates.extend([
                ("gfpgan", os.path.join("models", "gfpgan", "GFPGANv1.4.onnx")),
                ("gfpgan", os.path.join("models", "gfpgan", "gfpgan.onnx")),
            ])
        if self.mode in ("auto", "codeformer"):
            candidates.append(
                ("codeformer", os.path.join("models", "codeformer", "codeformer.onnx"))
            )

        onnx_match = next(((name, p) for name, p in candidates if os.path.isfile(p)), None)
        if onnx_match is not None:
            name, path = onnx_match
            try:
                import onnxruntime as ort

                providers = ort.get_available_providers()
                if "CUDAExecutionProvider" in providers:
                    sess = ort.InferenceSession(
                        path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                    )
                    self._ort_session = sess
                    self._ort_input_name = sess.get_inputs()[0].name
                    input_names = [i.name for i in sess.get_inputs()]
                    self._ort_has_weight = "weight" in input_names or "w" in input_names
                    self._ort_weight_name = (
                        "weight" if "weight" in input_names else ("w" if "w" in input_names else None)
                    )
                    self.backend = f"{name}_onnx"
                    logger.info(f"FaceEnhancer: đã nạp {self.backend} từ {path} trên CUDA.")
                    return
            except Exception as exc:
                logger.info(f"FaceEnhancer: không nạp được ONNX {path} ({exc}).")

        # 2. Try Python gfpgan.GFPGANer if installed and weights exist
        if self.mode in ("auto", "gfpgan"):
            pth_path = os.path.join("models", "gfpgan", "GFPGANv1.4.pth")
            if os.path.isfile(pth_path):
                try:
                    from gfpgan import GFPGANer

                    self._gfpganer = GFPGANer(
                        model_path=pth_path,
                        upscale=1,
                        arch="clean",
                        channel_multiplier=2,
                        bg_upsampler=None,
                        device=self.device,
                    )
                    self.backend = "gfpgan"
                    logger.info(f"FaceEnhancer: đã nạp GFPGANer từ {pth_path} trên CUDA.")
                    return
                except Exception as exc:
                    logger.info(f"FaceEnhancer: không nạp được GFPGANer ({exc}).")

        self.backend = "y_clahe_unsharp"
        logger.info(
            "FaceEnhancer: chưa có model/gói GFPGAN/CodeFormer trên GPU -> kích hoạt Y-CLAHE + Unsharp Mask đa tầng "
            "(kênh Y, mouth_only=%s, INTER_LANCZOS4).",
            self.mouth_only,
        )

    def _get_clahe(self, clip_limit: float):
        key = round(float(clip_limit), 2)
        inst = self._clahe_cache.get(key)
        if inst is None:
            inst = cv2.createCLAHE(clipLimit=max(0.5, key), tileGridSize=(4, 4))
            self._clahe_cache[key] = inst
        return inst

    def enhance_mouth_patch(
        self,
        patch_bgr: np.ndarray,
        mask_u8: np.ndarray | None,
        upscale: float,
        amount: float,
        detail_amount: float = 0.0,
        clahe_clip: float = 1.5,
        clahe_strength: float = 0.30,
        threshold: float = 3.0,
    ) -> np.ndarray:
        """Thresholded Y-Channel Unsharp Mask: chỉ làm nét cạnh răng & vân môi (bỏ qua da má phẳng),
        giữ nguyên sắc độ môi/răng (Cr/Cb) và chặn min/max lân cận để không sinh quầng đen."""
        if patch_bgr is None or patch_bgr.size == 0 or self.mode in ("off", "none"):
            return patch_bgr
        amount = min(0.50, max(0.0, float(amount)))
        detail_amount = max(0.0, float(detail_amount))
        thr = max(0.5, float(threshold))
        ycrcb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
        y_u8 = ycrcb[:, :, 0]
        if (
            upscale < 2.2
            and clahe_strength > 0.005
            and clahe_clip > 0.5
            and y_u8.shape[0] >= 8
            and y_u8.shape[1] >= 8
        ):
            y_c = self._get_clahe(clahe_clip).apply(y_u8)
            eff_clahe = float(np.clip(clahe_strength, 0.0, 0.25))
            if mask_u8 is not None and mask_u8.shape == y_u8.shape:
                w = (mask_u8.astype(np.float32) / 255.0) * eff_clahe
            else:
                w = eff_clahe
            y_f = y_u8.astype(np.float32)
            y_u8 = np.clip(y_f + (y_c.astype(np.float32) - y_f) * w + 0.5, 0.0, 255.0).astype(np.uint8)
        out_y = y_u8
        if amount > 0.001:
            sigma = float(np.clip(0.9 * upscale, 1.0, 2.8))
            blur = cv2.GaussianBlur(out_y, (0, 0), sigma)
            out_f = out_y.astype(np.float32)
            diff = out_f - blur.astype(np.float32)
            edge_w = np.clip((np.abs(diff) - thr) / thr, 0.0, 1.0)
            sharp = np.clip(out_f + diff * (amount * edge_w) + 0.5, 0.0, 255.0).astype(np.uint8)
            k = max(3, int(round(upscale)) | 1)
            kernel = np.ones((k, k), np.uint8)
            out_y = cv2.min(cv2.max(sharp, cv2.erode(out_y, kernel)), cv2.dilate(out_y, kernel))
        if detail_amount > 0.001:
            sigma_d = float(np.clip(0.45 * upscale, 0.65, 1.5))
            blur_d = cv2.GaussianBlur(out_y, (0, 0), sigma_d)
            out_f = out_y.astype(np.float32)
            diff_d = out_f - blur_d.astype(np.float32)
            edge_d = np.clip((np.abs(diff_d) - thr) / thr, 0.0, 1.0)
            sharp_d = np.clip(out_f + diff_d * (detail_amount * edge_d) + 0.5, 0.0, 255.0).astype(np.uint8)
            kernel_d = np.ones((3, 3), np.uint8)
            out_y = cv2.min(cv2.max(sharp_d, cv2.erode(out_y, kernel_d)), cv2.dilate(out_y, kernel_d))
        ycrcb[:, :, 0] = out_y
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def release(self):
        self._ort_session = None
        self._gfpganer = None
        self._clahe_cache.clear()
        self.backend = "y_clahe_unsharp"

    @property
    def is_neural(self) -> bool:
        return self.backend not in ("unsharp", "y_clahe_unsharp", "off", "none")

    def _run_neural(self, img_bgr: np.ndarray) -> np.ndarray | None:
        h, w = img_bgr.shape[:2]
        if self._ort_session is not None:
            img = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = (rgb - 0.5) / 0.5
            inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            feeds = {self._ort_input_name: inp}
            if self._ort_has_weight and self._ort_weight_name:
                feeds[self._ort_weight_name] = np.array(self.weight, dtype=np.float64)
            out = self._ort_session.run(None, feeds)[0]
            out = np.squeeze(out, axis=0)
            out = np.transpose(out, (1, 2, 0))
            out = np.clip((out * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            enhanced = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            enhanced = cv2.resize(enhanced, (w, h), interpolation=cv2.INTER_LANCZOS4)
            return cv2.addWeighted(enhanced, self.weight, img_bgr, 1.0 - self.weight, 0)

        if self._gfpganer is not None:
            _, restored, restored_img = self._gfpganer.enhance(
                img_bgr,
                has_aligned=False,
                only_center_face=True,
                paste_back=True,
                weight=self.weight,
            )
            full_out = restored_img if restored_img is not None else (restored[0] if restored else None)
            if full_out is not None:
                enhanced = cv2.resize(full_out, (w, h), interpolation=cv2.INTER_LANCZOS4)
                return cv2.addWeighted(enhanced, self.weight, img_bgr, 1.0 - self.weight, 0)
        return None

    def enhance(self, face_bgr: np.ndarray) -> np.ndarray:
        if not self.is_neural or face_bgr is None or face_bgr.size == 0:
            return face_bgr

        try:
            h, w = face_bgr.shape[:2]
            if self.mouth_only and h >= 24 and w >= 24:
                y0, y1 = int(h * 0.42), h
                x0, x1 = int(w * 0.08), int(w * 0.92)
                if self._gfpganer is not None or self._ort_session is not None:
                    # GFPGAN (PTH & ONNX) bắt buộc nhận toàn bộ khuôn mặt (has_aligned=False) rồi mới cắt vùng miệng hòa trộn
                    enhanced_full = self._run_neural(face_bgr)
                    enhanced_roi = enhanced_full[y0:y1, x0:x1] if enhanced_full is not None else None
                else:
                    roi = face_bgr[y0:y1, x0:x1]
                    enhanced_roi = self._run_neural(roi)
                if enhanced_roi is None:
                    return face_bgr
                rh, rw = y1 - y0, x1 - x0
                mask = np.zeros((rh, rw), dtype=np.float32)
                pad_y = max(2, int(rh * 0.14))
                pad_x = max(2, int(rw * 0.12))
                mask[pad_y:max(pad_y + 1, rh - pad_y // 2), pad_x:max(pad_x + 1, rw - pad_x)] = 1.0
                mask = cv2.GaussianBlur(mask, (0, 0), max(2.0, min(rh, rw) * 0.08))[..., None]
                out = face_bgr.copy()
                base = out[y0:y1, x0:x1].astype(np.float32)
                out[y0:y1, x0:x1] = np.clip(base + (enhanced_roi.astype(np.float32) - base) * mask + 0.5, 0, 255).astype(np.uint8)
                return out

            enhanced = self._run_neural(face_bgr)
            if enhanced is not None:
                return enhanced
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"FaceEnhancer ({self.backend}) lỗi suy luận -> bỏ qua: {exc}")

        return face_bgr


def get_enhancer_status(device: str | None = None) -> dict:
    """Trả về trạng thái thực tế của bộ làm nét khuôn mặt (không giữ VRAM lâu dài)."""
    try:
        import torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        dev = device or "cpu"
    try:
        from config import CONFIG
        av_cfg = (CONFIG.get("avatar") or {}) if isinstance(CONFIG, dict) else {}
    except Exception:
        av_cfg = {}
    mode = str(os.getenv("AVATAR_FACE_ENHANCE", "") or av_cfg.get("face_enhance", "auto")).strip().lower()
    mouth_only = bool(av_cfg.get("mouth_only_enhance", True))
    onnx_p = os.path.join("models", "gfpgan", "GFPGANv1.4.onnx")
    pth_p = os.path.join("models", "gfpgan", "GFPGANv1.4.pth")
    active = False
    backend = "y_clahe_unsharp"
    if mode in ("off", "none"):
        backend = "off"
    elif mode == "unsharp":
        backend = "y_clahe_unsharp"
    elif dev == "cuda":
        if os.path.isfile(onnx_p):
            try:
                import onnxruntime as ort
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    active = True
                    backend = "gfpgan_onnx"
            except Exception:
                pass
        if not active and os.path.isfile(pth_p):
            try:
                import gfpgan  # noqa: F401
                active = True
                backend = "gfpgan"
            except Exception:
                pass
    return {
        "active": active,
        "backend": backend,
        "mode": mode,
        "mouth_only": mouth_only,
        "device": dev,
        "gfpgan_onnx": os.path.isfile(onnx_p),
        "gfpgan_pth": os.path.isfile(pth_p),
    }
