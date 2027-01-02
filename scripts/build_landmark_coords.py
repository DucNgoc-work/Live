"""Dựng coords_ultralight.json và coords_musetalk.json từ frames/ của các nhân vật (CPU).

  python scripts/build_landmark_coords.py            # tất cả
  python scripts/build_landmark_coords.py minhthu chinh
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

from avatars.coords import save_coords
from avatars.face_landmarks import build_coords


def main():
    torch.set_num_threads(2)
    base = ROOT / "data" / "avatars"
    ids = sys.argv[1:] or sorted(d.name for d in base.iterdir() if (d / "frames").is_dir())
    failed = 0
    for aid in ids:
        t0 = time.perf_counter()
        paths = sorted(str(p) for ext in ("*.jpg", "*.png") for p in (base / aid / "frames").glob(ext))
        try:
            for model, boxes in build_coords(paths).items():
                save_coords(str(base / aid), model, boxes)
                m = np.mean(boxes, axis=0)
                print(f"[OK] {aid:10s} {model:10s} n={len(boxes)} khung trung bình {m[2]:.0f}x{m[3]:.0f}")
        except Exception as exc:
            failed += 1
            print(f"[LỖI] {aid}: {exc}")
        print(f"     {aid}: {time.perf_counter() - t0:.1f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
