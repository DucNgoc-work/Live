import os
import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger("FaceEnhancer")


class FaceEnhancer:
    """Optional GPU face enhancer (GFPGAN / CodeFormer) with safe fallback to unsharp mask."""

    def __init__(self, device: str = "cpu", mode: str = "auto", weight: float = 0.65):
        self.device = device
        env_mode = os.getenv("AVATAR_FACE_ENHANCE", "").strip().lower()
        self.mode = (env_mode or mode or "auto").strip().lower()
        self.weight = float(np.clip(weight if weight is not None else 0.65, 0.0, 1.0))
        self.backend = "unsharp"
        self._ort_session = None
        self._ort_input_name = None
        self._ort_has_weight = False
        self._gfpganer = None
        self._err_logged = False
        self._init_backend()

    def _init_backend(self):
        if self.mode in ("off", "none", "unsharp"):
            return
        if self.device != "cuda":
            logger.info("FaceEnhancer: không có GPU CUDA -> dùng unsharp mask.")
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

        logger.info("FaceEnhancer: chưa có model GFPGAN/CodeFormer trên GPU -> dùng unsharp mask L-channel.")

    def release(self):
        self._ort_session = None
        self._gfpganer = None
        self.backend = "unsharp"

    @property
    def is_neural(self) -> bool:
        return self.backend not in ("unsharp", "off", "none")

    def enhance(self, face_bgr: np.ndarray) -> np.ndarray:
        if not self.is_neural or face_bgr is None or face_bgr.size == 0:
            return face_bgr

        try:
            h, w = face_bgr.shape[:2]
            if self._ort_session is not None:
                img = cv2.resize(face_bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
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
                return cv2.addWeighted(enhanced, self.weight, face_bgr, 1.0 - self.weight, 0)

            if self._gfpganer is not None:
                _, restored, _ = self._gfpganer.enhance(
                    face_bgr,
                    has_aligned=True,
                    only_center_face=True,
                    paste_back=False,
                    weight=self.weight,
                )
                if restored:
                    enhanced = cv2.resize(restored[0], (w, h), interpolation=cv2.INTER_LANCZOS4)
                    return cv2.addWeighted(enhanced, self.weight, face_bgr, 1.0 - self.weight, 0)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"FaceEnhancer ({self.backend}) lỗi suy luận -> bỏ qua: {exc}")

        return face_bgr
