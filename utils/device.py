"""Nhận diện phần cứng, là nơi duy nhất quyết định chạy CPU hay GPU.

ENABLE_GPU_MODELS (biến môi trường, hoặc runtime.enable_gpu_models trong config.yaml):
  auto  : dùng GPU khi máy có CUDA (mặc định)
  true  : như auto, nhưng ghi cảnh báo khi máy không có CUDA
  false : luôn chạy CPU, kể cả khi máy có CUDA
"""
from __future__ import annotations

import os
from functools import lru_cache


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
    }
