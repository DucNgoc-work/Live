"""
Kiểm tra tính hợp lệ của file trọng số ultralight.pth trước khi nạp vào LiveTalking cổng 8030:
  - Kiểm tra load_state_dict(strict=True) khớp 100% kiến trúc Model(6, mode='hubert').
  - Chạy thử 1 warmup + 5 forward pass trên CPU (đo ms/frame).
  - Xác nhận output có shape [1, 3, 160, 160], không NaN/Inf và nằm trong [0.0, 1.0].

Ví dụ:
  python training/ultralight/verify_ultralight_weights.py --weights data/avatars/tam/ultralight.pth
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avatars.ultralight.unet import Model as UltralightUNet


def verify_weights(weights_path: str, runs: int = 5) -> dict:
    p = Path(weights_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {p}")

    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    meta = {}
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        meta = {k: v for k, v in raw.items() if k != "state_dict"}
        state = raw["state_dict"]
    elif isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        meta = {k: v for k, v in raw.items() if k != "model"}
        state = raw["model"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise ValueError(f"Định dạng checkpoint không hợp lệ: {type(raw)}")

    clean_state = {k.replace("module.", ""): v for k, v in state.items()}
    model = UltralightUNet(6, mode="hubert").eval()
    incompatible = model.load_state_dict(clean_state, strict=True)
    assert len(incompatible.missing_keys) == 0 and len(incompatible.unexpected_keys) == 0

    torch.set_num_threads(2)
    img = torch.zeros((1, 6, 160, 160), dtype=torch.float32)
    aud = torch.zeros((1, 16, 32, 32), dtype=torch.float32)
    with torch.inference_mode():
        _ = model(img, aud)  # warmup
        t0 = time.perf_counter()
        out = None
        for _ in range(max(1, runs)):
            out = model(img, aud)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / float(max(1, runs))

    assert out is not None and tuple(out.shape) == (1, 3, 160, 160), f"Sai output shape: {None if out is None else out.shape}"
    assert bool(torch.isfinite(out).all()), "Output chứa NaN hoặc Inf!"
    out_min = float(out.min().item())
    out_max = float(out.max().item())
    assert 0.0 <= out_min and out_max <= 1.0, f"Output ngoài [0,1]: min={out_min}, max={out_max}"

    return {
        "weights": str(p),
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        "format": "wrapped_dict" if meta else "pure_state_dict",
        "meta": meta,
        "num_tensors": len(clean_state),
        "output_shape": list(out.shape),
        "out_range": [round(out_min, 4), round(out_max, 4)],
        "cpu_avg_ms_per_frame": round(avg_ms, 2),
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra file trọng số ultralight.pth (strict=True)")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    res = verify_weights(args.weights, runs=args.runs)
    for k, v in res.items():
        print(f"  {k}: {v}")
    print("VERIFY_ULTRALIGHT_WEIGHTS: PASS")


if __name__ == "__main__":
    main()
