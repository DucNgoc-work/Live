"""Chọn thiết bị suy luận, bật tối ưu CUDA và giải phóng VRAM dùng chung cho mọi model."""
import contextlib
import functools
import gc
import threading
from concurrent.futures import ThreadPoolExecutor

_CUDA_READY = False
_GPU_THREAD_NAME = "gpu-worker"
_GPU_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_GPU_THREAD_NAME)


def on_gpu_thread(fn):
    """Luôn chạy fn trên một luồng GPU duy nhất, sống suốt chương trình.

    cudnn.benchmark lưu kết quả dò thuật toán riêng cho từng luồng: suy luận ở luồng mới của mỗi câu nói
    sẽ phải dò lại toàn bộ lớp tích chập, làm câu nào cũng mở chậm nhiều giây dù model đã làm nóng.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if threading.current_thread().name.startswith(_GPU_THREAD_NAME):
            return fn(*args, **kwargs)
        return _GPU_EXECUTOR.submit(fn, *args, **kwargs).result()
    return wrapper


def get_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            _configure_cuda()
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _configure_cuda():
    global _CUDA_READY
    if _CUDA_READY:
        return
    import torch
    from config import CONFIG

    torch.backends.cudnn.benchmark = bool((CONFIG.get("performance") or {}).get("cudnn_benchmark", False))
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    _CUDA_READY = True


def autocast_fp16(device: str):
    """Half precision trên CUDA, không làm gì trên CPU/MPS."""
    if device == "cuda":
        import torch

        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _empty_cuda_cache():
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_vram():
    """Thu hồi bộ nhớ sau khi đã bỏ mọi tham chiếu tới model (chạy trên gpu-worker để không xung đột stream)."""
    gc.collect()
    try:
        import torch

        if not torch.cuda.is_available():
            return
        if threading.current_thread().name.startswith(_GPU_THREAD_NAME):
            _empty_cuda_cache()
        else:
            _GPU_EXECUTOR.submit(_empty_cuda_cache).result(timeout=10.0)
    except Exception:
        pass
