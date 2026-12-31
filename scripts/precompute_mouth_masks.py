"""
Tính lại data/avatars/<id>/mouth_masks.npz (mặt nạ môi BiSeNet) cho các nhân vật.
Dùng: python scripts/precompute_mouth_masks.py [avatar_id ...]   (bỏ trống = tất cả)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import cv2
import torch

torch.set_num_threads(2)
cv2.setNumThreads(1)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from avatars.wav2lip.mouth_masks import build_mouth_masks


def main() -> None:
    ids = sys.argv[1:] or sorted(d.name for d in (ROOT / "data" / "avatars").iterdir() if (d / "coords.json").is_file())
    for aid in ids:
        t0 = time.perf_counter()
        info = build_mouth_masks(str(ROOT / "data" / "avatars" / aid))
        print(f"[OK] {aid}: {info['frames']} khung, nhận ra môi {info['lips_found']}/{info['keyframes']} khung khóa, {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
