"""
Kiểm tra trạng thái CUDA/GPU và chạy suy luận thật (không fallback) cho cả 3 mô hình:
  - wav2lip
  - musetalk
  - ultralight

Chạy trên máy dev hoặc máy GPU NVIDIA:
  python scripts/verify_models_gpu.py --avatar_id tam
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from avatars.musetalk_avatar import MuseTalkAvatar
from avatars.ultralight_avatar import UltralightAvatar
from avatars.wav2lip_avatar import Wav2LipAvatar
from utils.audio import decode_bytes_to_pcm16


def _pick_loud_window(avatar_id: str) -> np.ndarray:
    ref_wav = PROJECT_ROOT / "data" / "avatars" / avatar_id / "ref.wav"
    pcm48 = decode_bytes_to_pcm16(ref_wav.read_bytes(), target_rate=48000)
    w = 19200
    best_e = max(
        (int(s * 48000) for s in np.linspace(0.5, min(3.5, pcm48.size / 48000 - 0.5), 20)),
        key=lambda e: float(np.mean((pcm48[max(0, e - w) : e].astype(np.float32) / 32768.0) ** 2)),
    )
    return pcm48[max(0, best_e - w) : best_e]


def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_model(name: str, cls, avatar_id: str, seg: np.ndarray, runs: int = 3):
    t0 = time.perf_counter()
    av = cls(avatar_id=avatar_id, fps=25)
    t_load = time.perf_counter() - t0

    if name == "wav2lip":
        loaded = av.model is not None
    elif name == "musetalk":
        loaded = (av.unet is not None and av.vae is not None and av.whisper is not None)
    else:
        loaded = (av.model is not None and av.audio_feat is not None)

    assert loaded, f"[{name}] Model CHƯA nạp được -> bị fallback!"

    times_ms = []
    mouth_diff = 0.0
    for i in range(runs):
        av.index = 10
        av.direction = 1
        _sync_cuda()
        t1 = time.perf_counter()
        out = av.get_frame(seg, force_lip=True)
        _sync_cuda()
        dt = (time.perf_counter() - t1) * 1000.0
        times_ms.append(dt)
        if i == runs - 1:
            base = av.frames[10]
            y1, y2, x1, x2 = av.get_face_yxyx(10, base.shape[:2])
            mouth_diff = float(np.mean(np.abs(
                out[y1 + (y2 - y1) // 2 : y2, x1:x2].astype(np.float32)
                - base[y1 + (y2 - y1) // 2 : y2, x1:x2].astype(np.float32)
            )))

    assert not av._err_logged, f"[{name}] Phát sinh lỗi trong get_frame -> bị fallback!"
    assert mouth_diff > 0.5, f"[{name}] Khẩu hình không thay đổi (mouth_diff={mouth_diff:.2f})!"

    steady_ms = float(np.mean(times_ms[1:])) if len(times_ms) > 1 else times_ms[0]
    fps_est = 1000.0 / max(1e-3, steady_ms)
    print(
        f"  [PASS] {name:10s} | device={av.device.upper():4s} | load={t_load:5.2f}s "
        f"| first={times_ms[0]:7.1f}ms | steady={steady_ms:7.1f}ms (~{fps_est:4.1f} FPS) "
        f"| mouth_diff={mouth_diff:.2f} | fallback=False"
    )

    del av
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--avatar_id", default="tam")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    print("=== TRẠNG THÁI PYTORCH / CUDA ===")
    print(
        f"  PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} "
        f"| GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-only'}"
    )
    try:
        import onnxruntime as ort
        print(f"  ONNXRuntime: {ort.__version__} | Providers: {ort.get_available_providers()}")
    except Exception as exc:
        print(f"  ONNXRuntime: lỗi ({exc})")

    seg = _pick_loud_window(args.avatar_id)
    print(f"\n=== KIỂM TRA SUY LUẬN THẬT 3 MÔ HÌNH (avatar='{args.avatar_id}') ===")
    bench_model("wav2lip", Wav2LipAvatar, args.avatar_id, seg, runs=args.runs)
    bench_model("ultralight", UltralightAvatar, args.avatar_id, seg, runs=args.runs)
    bench_model("musetalk", MuseTalkAvatar, args.avatar_id, seg, runs=min(2, args.runs))
    print("\nALL_3_MODELS_VERIFIED_REAL_INFERENCE!")


if __name__ == "__main__":
    main()
