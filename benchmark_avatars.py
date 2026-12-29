"""Kiểm tra trạng thái GPU/mô hình thật và đo ms/khung cho wav2lip, musetalk, ultralight.

Chạy:  venv\\Scripts\\python.exe benchmark_avatars.py [avatar_id] [n_frames]
"""
import sys
import time

import numpy as np
import torch

from avatars import create_avatar

avatar_id = sys.argv[1] if len(sys.argv) > 1 else "chinh"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 60

print(f"torch {torch.__version__} | cuda={torch.cuda.is_available()} | "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# Cửa sổ âm thanh 48kHz giả lập giọng nói (sóng điều biến) dài 0.4s như pipeline thật
sr, win = 48000, int(48000 * 0.4)
t = np.arange(win) / sr


def audio(i):
    env = 0.3 * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * (t + i / 25)))
    return (env * np.sin(2 * np.pi * 180 * t) + 0.05 * np.random.randn(win)).astype(np.float32)


for model in ("wav2lip", "musetalk", "ultralight"):
    av = create_avatar(model, avatar_id)
    real = {
        "wav2lip": av.model is not None if hasattr(av, "model") else False,
        "musetalk": all(getattr(av, k, None) is not None for k in ("unet", "vae", "whisper")),
        "ultralight": getattr(av, "model", None) is not None,
    }[model]
    for i in range(3):
        av.get_frame(audio(i))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n):
        av.get_frame(audio(i))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / n
    fell_back = getattr(av, "_err_logged", False)
    status = "MÔ HÌNH THẬT" if real and not fell_back else "FALLBACK"
    print(f"RESULT {model:11s} device={av.device} {status:13s} {ms:7.1f} ms/khung ({1000/ms:5.1f} fps)")
