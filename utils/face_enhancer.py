"""Làm nét khuôn mặt sau khẩu hình bằng ONNX Runtime (CUDA nếu có, không thì CPU).

Chép một trong các tệp sau vào models/enhancers/, models/gfpgan/ hoặc models/codeformer/ (không phân biệt hoa thường, "-" hay "_"):
  GPEN-BFR-256.onnx, GFPGANv1.4.onnx, CodeFormer.onnx  - phục hồi khuôn mặt
  RealESRGAN*.onnx                                     - chỉ phóng nét ô 96x96 của Wav2Lip, dùng khi không có tệp ở trên

ENHANCE_MODE (biến môi trường, hoặc avatar.enhance_mode trong config.yaml):
  auto   fast nếu có tệp ONNX hợp lệ, không có thì off (mặc định)
  off    không chạy
  fast   ưu tiên GPEN 256
  sharp  ưu tiên GFPGAN hoặc CodeFormer 512, chậm hơn nhiều
Không có tệp thì không làm gì và ghi cảnh báo, không bao giờ báo là đang bật.
"""
from __future__ import annotations

import ctypes
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from config import CONFIG
from utils.device import has_cuda
from utils.logger import get_logger

logger = get_logger("FaceEnhancerONNX")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ENHANCER_DIRS = tuple(MODELS_DIR / d for d in ("enhancers", "gfpgan", "codeformer"))
MODES = ("auto", "off", "fast", "sharp")
ALPHA = 0.70
LIP_CRISP = 0.45  # làm rõ viền môi, răng trên ảnh 512 trước khi dán lại
SKIN_MEMORY = 0.35  # phần chi tiết da giữ lại từ khung trước để viền da không nhấp nháy
SENTENCE_BUDGET_S = 60.0  # phần của giới hạn 120 giây mỗi câu được dành cho bước làm nét
MIN_FREE_MB = 450

# So khớp trên tên đã bỏ ký tự đặc biệt
_FACE = {"gpen": r"^gpen(bfr)?256", "gfpgan": r"^gfpgan", "codeformer": r"^codeformer"}
_ORDER = {"fast": ("gpen", "gfpgan", "codeformer"), "sharp": ("gfpgan", "codeformer", "gpen")}

# (tâm ô vuông, cạnh ô vuông) theo chiều cao khuôn mặt, suy từ mẫu căn mặt mà từng model được huấn luyện:
# GPEN 256 dùng mẫu ArcFace (mắt 0.40, miệng 0.72), hai model 512 dùng mẫu FFHQ (mắt 0.47, miệng 0.73)
_CROP = {"gpen": (0.47, 1.26)}
_CROP_FFHQ = (0.40, 1.52)

_lock = threading.Lock()
_loaded: tuple | None = None  # (khóa tệp, Enhancer hoặc None)
_errors: dict[str, str] = {}


def requested_mode() -> str:
    val = os.getenv("ENHANCE_MODE", "").strip().lower()
    if val not in MODES:
        val = str((CONFIG.get("avatar", {}) or {}).get("enhance_mode") or "auto").strip().lower()
    return val if val in MODES else "auto"


def find_enhancer(mode: str | None = None) -> tuple[Path, str] | None:
    """(tệp, loại) theo thứ tự ưu tiên của chế độ; loại là gpen, gfpgan, codeformer hoặc sr."""
    want = mode or requested_mode()
    files = [
        (p, re.sub(r"[^a-z0-9]", "", p.stem.lower()))
        for d in ENHANCER_DIRS if d.is_dir() for p in sorted(d.glob("*.onnx")) if p.stat().st_size > 1024
    ]
    for kind in _ORDER["sharp" if want == "sharp" else "fast"]:
        for p, name in files:
            if re.match(_FACE[kind], name):
                return p, kind
    return next(((p, "sr") for p, name in files if "esrgan" in name), None)


def _file_key(path: Path) -> str:
    st = path.stat()
    return f"{path.name}:{st.st_size}:{st.st_mtime_ns}"


def effective() -> tuple[str, Path | None, str]:
    """(chế độ thật sự, tệp, loại). auto = fast khi có tệp; thiếu tệp hoặc tệp đã nạp lỗi thì off."""
    mode = requested_mode()
    if mode == "off":
        return "off", None, ""
    found = find_enhancer(mode)
    if found is None or _file_key(found[0]) in _errors:
        return "off", None, ""
    return ("fast" if mode == "auto" else mode), found[0], found[1]


def cache_tag() -> str:
    """Phần của khóa cache video: enhancer_name và enhance_mode đang có hiệu lực."""
    mode, path, _ = effective()
    return f"enhancer_name={_file_key(path) if path else 'none'}|enhance_mode={mode}"


def status() -> dict:
    mode, path, kind = effective()
    found = find_enhancer()
    err = _errors.get(_file_key(found[0]), "") if found else ""
    enh = _loaded[1] if _loaded else None
    return {
        "enhance_mode": mode,
        "requested_mode": requested_mode(),
        "enhancer_name": path.name if path else "",
        "kind": kind,
        "ms_per_frame": round(enh.ms) if enh is not None and path and enh.path == path else None,
        "error": err,
        "device": enh.device if enh is not None and path and enh.path == path else "",
        "folder": "models/enhancers",
        "hint": "" if path else ("Đang tắt" if requested_mode() == "off" else err or "Chưa có models/enhancers/GPEN-BFR-256.onnx"),
    }


def _free_commit_mb() -> float:
    if os.name != "nt":
        return float("inf")

    class _Mem(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"v{i}", ctypes.c_ulonglong) for i in range(7)]

    m = _Mem()
    m.n = ctypes.sizeof(m)
    return m.v3 / 1048576.0 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else float("inf")


class Enhancer:
    """Một phiên ONNX. Kích thước, dải giá trị và thứ tự kênh được dò từ chính tệp model."""

    def __init__(self, path: Path, kind: str):
        import onnxruntime as ort

        need = MIN_FREE_MB + 2.5 * path.stat().st_size / 1048576.0
        free = _free_commit_mb()
        if free < need:
            raise MemoryError(f"cần khoảng {need:.0f} MB bộ nhớ trống nhưng chỉ còn {free:.0f} MB")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        opt.log_severity_level = 3
        opt.enable_cpu_mem_arena = False
        opt.enable_mem_pattern = False
        providers: list = ["CPUExecutionProvider"]
        if has_cuda() and "CUDAExecutionProvider" in ort.get_available_providers():
            # Mặc định ORT xin VRAM gấp đôi mỗi lần thiếu; lấy đúng phần cần để còn chỗ cho viXTTS và model khẩu hình
            cuda = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0"}
            providers.insert(0, ("CUDAExecutionProvider", cuda))
        self.sess = ort.InferenceSession(str(path), opt, providers=providers)
        self.device = "cuda" if self.sess.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        self.path, self.kind, self.ms = path, kind, 0.0
        self.img_in = next((i for i in self.sess.get_inputs() if len(i.shape) == 4), None)
        if self.img_in is None or self.img_in.shape[1] != 3:
            raise ValueError("đầu vào phải là ảnh NCHW 3 kênh")
        dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
        if self.img_in.type not in dtypes:
            raise ValueError(f"chưa hỗ trợ kiểu đầu vào {self.img_in.type}")
        self.dtype = dtypes[self.img_in.type]
        self.extra = {}
        for i in self.sess.get_inputs():
            if i.name != self.img_in.name:  # CodeFormer có thêm độ trung thực w
                dt = {"tensor(double)": np.float64, "tensor(float16)": np.float16}.get(i.type, np.float32)
                self.extra[i.name] = np.full([d if isinstance(d, int) else 1 for d in i.shape], 0.8, dtype=dt)
        side = self.img_in.shape[2]
        self.size = side if isinstance(side, int) else (96 if kind == "sr" else 256 if kind == "gpen" else 512)
        self.signed, self.rgb = kind != "sr", True
        self.checked = False

    def _raw(self, bgr: np.ndarray, signed: bool, rgb: bool) -> np.ndarray:
        x = bgr[:, :, ::-1] if rgb else bgr
        x = x.astype(np.float32) / 255.0
        if signed:
            x = x * 2.0 - 1.0
        feed = {self.img_in.name: np.ascontiguousarray(x.transpose(2, 0, 1)[None]).astype(self.dtype), **self.extra}
        y = np.asarray(self.sess.run(None, feed)[0], dtype=np.float32)
        if y.ndim != 4 or y.shape[1] != 3 or not np.isfinite(y).all():
            raise ValueError(f"đầu ra không hợp lệ {y.shape}")
        y = y[0].transpose(1, 2, 0)
        if signed:
            y = (y + 1.0) * 0.5
        out = np.rint(np.clip(y * 255.0, 0, 255)).astype(np.uint8)
        return out[:, :, ::-1] if rgb else out

    def _check(self, bgr: np.ndarray) -> None:
        """Ảnh ra phải gần giống ảnh vào. Thử các quy ước chuẩn hóa và giữ cái khớp nhất, không khớp thì từ chối tệp."""
        best = None
        small = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        for signed, rgb in ((self.signed, True), (not self.signed, True), (self.signed, False)):
            out = cv2.resize(self._raw(bgr, signed, rgb), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            err = float(np.abs(out - small).mean())
            if best is None or err < best[0]:
                best = (err, signed, rgb)
            if err < 12.0:
                break
        if best[0] > 30.0:
            raise ValueError(f"ảnh ra lệch quá xa ảnh vào (sai số {best[0]:.0f}/255)")
        self.signed, self.rgb = best[1], best[2]
        self.checked = True

    def run(self, bgr: np.ndarray) -> np.ndarray:
        if not self.checked:
            self._check(bgr)
            self._raw(bgr, self.signed, self.rgb)
        t0 = time.perf_counter()
        out = self._raw(bgr, self.signed, self.rgb)
        ms = (time.perf_counter() - t0) * 1000.0
        self.ms = ms if not self.ms else 0.8 * self.ms + 0.2 * ms
        return out


def _reject(path: Path, exc: Exception) -> None:
    global _loaded
    _loaded = None
    if isinstance(exc, MemoryError):
        logger.warning(f"[MODEL] WARNING chưa chạy được enhancer {path.name}: {exc}. Câu này không được làm nét.")
        return
    # Lỗi của ONNX Runtime chứa cả đường dẫn trên máy, không đưa nguyên văn ra giao diện
    msg = "tệp ONNX hỏng hoặc tải thiếu" if "ONNXRuntimeError" in str(exc) else str(exc)
    _errors[_file_key(path)] = f"{path.name}: {msg}"
    logger.warning(f"[MODEL] WARNING tệp enhancer {path.name} không dùng được: {exc}. Đã tắt làm nét.")


def get_enhancer(kind_group: str = "face") -> Enhancer | None:
    """Phiên đang dùng cho nhóm "face" hoặc "sr", nạp ở lần gọi đầu. None nếu đang tắt, thiếu tệp hoặc tệp hỏng."""
    global _loaded
    mode, path, kind = effective()
    if path is None or (kind == "sr") != (kind_group == "sr"):
        return None
    with _lock:
        key = _file_key(path)
        if _loaded is None or _loaded[0] != key:
            _loaded = None
            try:
                _loaded = (key, Enhancer(path, kind))
                logger.info(f"[MODEL] enhancer={path.name} enhance_mode={mode} size={_loaded[1].size} device={_loaded[1].device} "
                            f"provider={_loaded[1].sess.get_providers()[0]}")
            except Exception as exc:
                _reject(path, exc)
                return None
        return _loaded[1]


def release() -> None:
    """Bỏ phiên ONNX đang giữ để trả VRAM; lần làm nét sau sẽ tự nạp lại."""
    global _loaded
    with _lock:
        _loaded = None


def log_model(weight_path: str, img_size: int, device: str = "cpu") -> None:
    """Dòng [MODEL] mỗi lần nạp trọng số khẩu hình, kèm cảnh báo rõ tệp nâng nét nào đang thiếu."""
    mode, path, _ = effective()
    logger.info(
        f"[MODEL] loaded={os.path.basename(str(weight_path))} device={device} img_size={img_size} "
        f"enhancer={path.name if path else 'off'} enhance_mode={mode}"
    )
    models = MODELS_DIR
    if os.path.basename(str(weight_path)) == "wav2lip.pth":
        logger.warning(
            f"[MODEL] WARNING thiếu {models / 'wav2lip_gan.pth'}: đang dùng bản 96x96 thường"
            + (", miệng được làm nét bằng enhancer." if path else " nên miệng bị mờ.")
        )
    if path is None and requested_mode() != "off":
        logger.warning(f"[MODEL] WARNING thiếu {models / 'enhancers' / 'GFPGANv1.4.onnx'} (hoặc GPEN-BFR-256.onnx): không có bước làm nét.")


class SentenceEnhancer:
    """Làm nét cho một câu. Quyết định chạy hay không một lần ở khung đầu để cả câu nét đều nhau."""

    def __init__(self, n_frames: int = 1, budget_s: float = SENTENCE_BUDGET_S, background: bool = False):
        # background: làm nét trên luồng riêng trong lúc luồng chính tiếp tục suy luận và ghép khung sau; phải gọi flush() trước khi đọc khung
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="enhance") if background else None
        self._jobs: list = []
        self._prev_detail: np.ndarray | None = None
        self.budget_s = float(budget_s)
        self.n_frames = max(1, int(n_frames))
        self.seconds = 0.0
        self.frames = 0
        self._decided = False
        self._enh: Enhancer | None = None

    @property
    def active(self) -> bool:
        return self._enh is not None

    def _start(self, group: str, sample: np.ndarray) -> None:
        self._decided = True
        enh = get_enhancer(group)
        if enh is None:
            return
        try:
            if not enh.ms:
                enh.run(cv2.resize(sample, (enh.size, enh.size), interpolation=cv2.INTER_AREA))
        except Exception as exc:
            _reject(enh.path, exc)
            return
        need = enh.ms * self.n_frames / 1000.0
        if need > self.budget_s:
            logger.warning(
                f"[MODEL] WARNING bỏ làm nét câu này: {self.n_frames} khung x {enh.ms:.0f} ms = {need:.0f} giây, "
                f"quá mức {self.budget_s:.0f} giây. Dùng GPEN-BFR-256 hoặc câu ngắn hơn."
            )
            return
        self._enh = enh

    def _run(self, img: np.ndarray) -> np.ndarray | None:
        t0 = time.perf_counter()
        try:
            out = self._enh.run(img)
        except Exception as exc:
            _reject(self._enh.path, exc)
            self._enh = None
            return None
        self.seconds += time.perf_counter() - t0
        self.frames += 1
        return out

    def _skin_memory(self, n: int) -> np.ndarray:
        if getattr(self, "_skin_w", None) is None or self._skin_w.shape[0] != n:
            core = np.zeros((n, n), np.float32)
            cv2.ellipse(core, (n // 2, int(0.72 * n)), (int(0.20 * n), int(0.14 * n)), 0, 0, 360, 1.0, -1)
            self._skin_w = (SKIN_MEMORY * (1.0 - cv2.GaussianBlur(core, (0, 0), 0.02 * n)))[:, :, None]
        return self._skin_w

    def upscale(self, pred: np.ndarray) -> np.ndarray:
        """Phóng nét ô khẩu hình bằng RealESRGAN, chỉ khi không có model phục hồi khuôn mặt."""
        if max(pred.shape[:2]) > 128 or effective()[2] != "sr":
            return pred
        if not self._decided:
            self._start("sr", pred)
        if self._enh is None or self._enh.kind != "sr":
            return pred
        side = self._enh.size
        out = self._run(pred if pred.shape[:2] == (side, side) else cv2.resize(pred, (side, side), interpolation=cv2.INTER_CUBIC))
        return pred if out is None else out

    def prepare(self, frame: np.ndarray, face_box: tuple[int, int, int, int]) -> bool:
        """Gọi trước khi ghép, để biết có cần giảm unsharp hay không."""
        if not self._decided and effective()[2] != "sr":
            y1, y2, x1, x2 = face_box
            self._start("face", frame[y1:y2, x1:x2])
        return self._enh is not None and self._enh.kind != "sr"

    def flush(self) -> None:
        """Chờ mọi khung làm nét xong. Từ đây bộ làm nét chạy tuần tự."""
        pool, self._pool = self._pool, None
        if pool is not None:
            try:
                for job in self._jobs:
                    job.result()
            finally:
                self._jobs = []
                pool.shutdown(wait=True)

    def restore(self, frame, face_box, paste_box, mask, roll: float = 0.0, alpha: float = ALPHA) -> None:
        if self._pool is not None:
            self._jobs.append(self._pool.submit(self._restore, frame, face_box, paste_box, mask, roll, alpha))
        else:
            self._restore(frame, face_box, paste_box, mask, roll, alpha)

    def _restore(
        self,
        frame: np.ndarray,
        face_box: tuple[int, int, int, int],
        paste_box: tuple[int, int, int, int],
        mask: np.ndarray,
        roll: float = 0.0,
        alpha: float = ALPHA,
    ) -> None:
        """
        Cắt ô vuông có đủ mắt, mũi, hàm theo đúng tỉ lệ căn mặt của model (_CROP),
        xoay thẳng theo roll, chạy model rồi chỉ trộn lại phần nằm trong mask (dưới đầu mũi tới cằm).
        """
        if self._enh is None or self._enh.kind == "sr":
            return
        y1, y2, x1, x2 = face_box
        fh = y2 - y1
        n = self._enh.size
        center, scale = _CROP.get(self._enh.kind, _CROP_FFHQ)
        side = scale * fh
        cx, cy = (x1 + x2) * 0.5, y1 + center * fh
        m = cv2.getRotationMatrix2D((cx, cy), float(roll), n / side)
        m[0, 2] += n * 0.5 - cx
        m[1, 2] += n * 0.5 - cy
        square = cv2.warpAffine(frame, m, (n, n), flags=cv2.INTER_AREA if n >= side else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = self._run(square)
        if out is None:
            return
        if out.shape[:2] != (n, n):
            out = cv2.resize(out, (n, n), interpolation=cv2.INTER_AREA)
        # Chỉ lấy chi tiết của model, giữ sáng tối và màu của khung đang ghép để không lộ mảng
        # (làm mờ rất rộng nên tính trên ảnh thu nhỏ 8 lần: 80 ms mỗi khung còn dưới 2 ms, kết quả như nhau)
        s = max(16, n // 8)
        diff = cv2.resize(square, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) - cv2.resize(out, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
        tone = cv2.resize(cv2.GaussianBlur(diff, (0, 0), s / 20.0), (n, n), interpolation=cv2.INTER_LINEAR)
        detail = out.astype(np.float32) + tone - square
        # Chủ yếu lấy độ nét sáng tối; model hay tự nhuộm môi hồng hơn nên phần đổi màu chỉ giữ một nửa
        light = (detail @ np.float32([0.114, 0.587, 0.299]))[:, :, None]
        detail = light + 0.5 * (detail - light)
        # Giữ một phần chi tiết của khung trước ở vùng da; môi và răng luôn lấy trọn khung hiện tại để không bóng mờ
        if self._prev_detail is not None:
            detail += self._skin_memory(n) * (self._prev_detail - detail)
        self._prev_detail = detail
        out = square + detail
        core = 1.0 - self._skin_memory(n) / SKIN_MEMORY  # 1 ở môi và miệng, 0 ở da
        out += LIP_CRISP * core * (out - cv2.GaussianBlur(out, (0, 0), n / 300.0))
        out = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
        py1, py2, px1, px2 = paste_box
        inv = cv2.invertAffineTransform(m)
        inv[0, 2] -= px1
        inv[1, 2] -= py1
        back = cv2.warpAffine(out, inv, (px2 - px1, py2 - py1), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        roi = frame[py1:py2, px1:px2]
        w = (np.clip(mask, 0.0, 1.0) * float(alpha))[..., None]
        roi[:] = np.rint(np.clip(back.astype(np.float32) * w + roi.astype(np.float32) * (1.0 - w), 0, 255)).astype(np.uint8)
