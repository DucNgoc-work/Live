"""Nhận diện phần cứng, là nơi duy nhất quyết định chạy CPU hay GPU.

ENABLE_GPU_MODELS (biến môi trường, hoặc runtime.enable_gpu_models trong config.yaml):
  auto  : dùng GPU khi máy có CUDA (mặc định)
  true  : như auto, nhưng ghi cảnh báo khi máy không có CUDA
  false : luôn chạy CPU, kể cả khi máy có CUDA
"""
from __future__ import annotations

import gc
import os
import shutil
import threading
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def gpu_models_flag() -> str:
    raw = os.getenv("ENABLE_GPU_MODELS")
    if raw is None or not raw.strip():
        try:
            from config import CONFIG

            raw = str((CONFIG.get("runtime", {}) or {}).get("enable_gpu_models", "auto"))
        except Exception:
            raw = "auto"
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return "true"
    if val in ("0", "false", "no", "off"):
        return "false"
    return "auto"


@lru_cache(maxsize=1)
def _cuda_info() -> tuple[bool, float, str]:
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return True, round(p.total_memory / 1024 ** 3, 2), str(p.name)
    except Exception:
        pass
    return False, 0.0, ""


def has_cuda() -> bool:
    """CUDA dùng được VÀ không bị tắt bằng ENABLE_GPU_MODELS=false."""
    return gpu_models_flag() != "false" and _cuda_info()[0]


def get_device() -> str:
    if has_cuda():
        return "cuda"
    if gpu_models_flag() != "false":
        try:
            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
    return "cpu"


def get_runtime_capabilities() -> dict:
    device = get_device()
    _, vram, name = _cuda_info()
    try:
        import torch

        threads = int(torch.get_num_threads())
    except Exception:
        threads = int(os.cpu_count() or 1)
    return {
        "device": device,
        "has_cuda": device == "cuda",
        "gpu_name": name if device == "cuda" else "",
        "vram_gb": vram if device == "cuda" else 0.0,
        "default_dtype": "float16" if device == "cuda" else "float32",
        "cpu_threads": threads,
        "enable_gpu_models": gpu_models_flag(),
        "batch_sizes": {k: auto_batch_size(k) for k in ("wav2lip", "ultralight", "musetalk")},
        "h264_nvenc": h264_nvenc_ok() if device == "cuda" else False,
    }


# (VRAM tối thiểu GB, batch). Card "8 GB" báo 8.0, card "12 GB" báo 12.0 nên để ngưỡng thấp hơn một chút.
_BATCH_TIERS = {
    "wav2lip": ((22, 64), (11, 32), (5.5, 16), (0, 8)),
    "wav2lip256": ((22, 32), (11, 16), (5.5, 8), (0, 4)),
    "ultralight": ((22, 32), (11, 16), (5.5, 8), (0, 4)),
    "musetalk": ((22, 16), (11, 8), (5.5, 4), (0, 2)),
}
_CPU_BATCH = {"wav2lip": 6, "wav2lip256": 2, "ultralight": 6, "musetalk": 1}


def auto_batch_size(kind: str, configured=None) -> int:
    """Batch suy luận theo tổng VRAM. configured là số nguyên dương thì dùng đúng số đó; "auto", 0 hoặc trống thì tự chọn."""
    try:
        want = int(configured)
    except (TypeError, ValueError):
        want = 0
    if want > 0:
        return want
    if not has_cuda():
        return _CPU_BATCH.get(kind, 2)
    vram = _cuda_info()[1]
    return next(bs for need, bs in _BATCH_TIERS.get(kind, _BATCH_TIERS["ultralight"]) if vram >= need)


def configure_runtime() -> None:
    """
    Gọi một lần lúc khởi động. Có CUDA thì để CPU chạy đủ luồng cho khâu ghép ảnh; không có thì giữ giới hạn luồng cũ.

    cudnn.benchmark theo runtime.cudnn_benchmark trong config.yaml, mặc định tắt vì nó dò lại thuật toán cho TỪNG luồng
    và từng kích thước đầu vào, còn server thì dựng mỗi câu trên một luồng bất kỳ. Đo trên RTX 3050: tốc độ ổn định như
    nhau (Wav2Lip 31 ms/16 khung, MuseTalk 350 ms/4 khung), nhưng mỗi luồng mới bị đứng thêm 1.5 giây và 4 giây.
    """
    import cv2
    import torch

    ensure_ffmpeg_on_path()
    if has_cuda():
        from config import CONFIG

        torch.backends.cudnn.benchmark = bool((CONFIG.get("runtime", {}) or {}).get("cudnn_benchmark", False))
        cv2.setNumThreads(max(2, (os.cpu_count() or 4) // 2))
        return
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    cv2.setNumThreads(1)


# Dựng mạng nơ-ron phải lần lượt: trong lúc from_pretrained() của transformers/diffusers chạy, mọi nn.Module tạo ở luồng
# khác cũng bị chuyển sang "meta" (rỗng) và hỏng với lỗi "Cannot copy out of meta tensor".
MODEL_BUILD_LOCK = threading.RLock()


def release_vram() -> None:
    """Trả VRAM không còn dùng về cho hệ thống (sau khi đã bỏ mọi tham chiếu tới model)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def vram_usage() -> dict:
    """VRAM thật của cả card (GB), gồm cả phần các chương trình khác và ONNX Runtime đang giữ."""
    if not has_cuda():
        return {"used_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0}
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"used_gb": round((total - free) / 1024 ** 3, 2), "free_gb": round(free / 1024 ** 3, 2), "total_gb": round(total / 1024 ** 3, 2)}


def run_split_on_oom(fn, *tensors):
    """fn(*tensors) -> mảng numpy theo lô. Hết VRAM thì dọn bộ đệm và chia đôi lô thay vì làm hỏng cả câu."""
    import numpy as np
    import torch

    n = int(tensors[0].shape[0])
    try:
        return fn(*tensors)
    except torch.cuda.OutOfMemoryError:
        if n <= 1:
            raise
    release_vram()
    half = n // 2
    return np.concatenate([run_split_on_oom(fn, *(t[:half] for t in tensors)), run_split_on_oom(fn, *(t[half:] for t in tensors))])


def load_state_dict_mmap(path, key: str | None = None) -> dict:
    """
    state_dict trỏ thẳng vào tệp qua ánh xạ CHỈ ĐỌC. torch.load(mmap=True) dùng copy-on-write nên trên Windows
    vẫn bị tính đủ dung lượng tệp vào bộ nhớ ảo; ánh xạ chỉ đọc thì không. Không ánh xạ được thì ném lỗi.
    """
    import warnings

    import numpy as np
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fake = torch.load(str(path), map_location="cpu", weights_only=False)
    if key:
        fake = fake[key]
    data = np.memmap(str(path), dtype=np.uint8, mode="r")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # mảng chỉ đọc: nơi gọi chỉ sao chép từ đây ra
        for name, t in fake.items():
            begin = int(t.untyped_storage()._checkpoint_offset) + t.storage_offset() * t.element_size()
            if t.numel() == 0 or not t.is_contiguous() or begin % t.element_size():
                raise ValueError(f"tensor {name} không đọc trực tiếp được")
            flat = torch.from_numpy(data[begin:begin + t.numel() * t.element_size()])
            out[name] = flat.view(t.dtype).view(tuple(t.shape))
    return out


def ensure_ffmpeg_on_path() -> str:
    """Tìm ffmpeg cả trong venv của dự án, để chạy thẳng venv/Scripts/python app.py (không activate) vẫn ghép được .mp4."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    sub = "Scripts" if os.name == "nt" else "bin"
    for folder in (Path(sys.executable).resolve().parent, Path(sys.prefix) / sub, ROOT / "venv" / sub):
        if (folder / exe).is_file():
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
            return str(folder / exe)
    return ""


@lru_cache(maxsize=1)
def _nvenc_probe() -> tuple[bool, str]:
    """Mã hóa thử thật. Chỉ xem `ffmpeg -encoders` là chưa đủ: encoder vẫn được liệt kê khi driver quá cũ."""
    ffmpeg = ensure_ffmpeg_on_path()
    if not ffmpeg:
        return False, "không tìm thấy ffmpeg"
    try:
        r = subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=25:d=0.4",
             "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p", "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
    except Exception as exc:
        return False, str(exc)
    lines = [ln.split("] ", 1)[-1] for ln in r.stderr.splitlines() if "nvenc" in ln.lower()]
    return r.returncode == 0, "" if r.returncode == 0 else " ".join(lines[:2])[:300]


def h264_nvenc_ok() -> bool:
    return has_cuda() and _nvenc_probe()[0]


def h264_nvenc_error() -> str:
    return "" if h264_nvenc_ok() else ("máy đang chạy CPU" if not has_cuda() else _nvenc_probe()[1])


def video_encoder_args() -> list[str]:
    if h264_nvenc_ok():
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]
