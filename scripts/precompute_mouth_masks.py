"""
Tính lại dữ liệu BiSeNet của các nhân vật:
  mouth_masks.npz    mặt nạ môi
  face_geometry.npz  góc nghiêng đầu, vùng mặt và vùng môi từng khung (căn thẳng mặt, mặt nạ theo hàm)
Dùng: python scripts/precompute_mouth_masks.py [--geometry] [avatar_id ...]   (bỏ trống = tất cả; --geometry: chỉ tệp thứ hai)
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

from avatars.face_landmarks import build_geometry
from avatars.wav2lip.mouth_masks import build_mouth_masks


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only_geo = "--geometry" in sys.argv[1:]
    ids = args or sorted(d.name for d in (ROOT / "data" / "avatars").iterdir() if (d / "coords.json").is_file())
    failed = 0
    for aid in ids:
        t0 = time.perf_counter()
        folder = ROOT / "data" / "avatars" / aid
        if not (folder / "frames").is_dir():
            print(f"[BỎ QUA] {aid}: thiếu {folder / 'frames'}")
            continue
        try:
            if not only_geo:
                info = build_mouth_masks(str(folder))
                print(f"[OK] {aid}: {info['frames']} khung, nhận ra môi {info['lips_found']}/{info['keyframes']} khung khóa")
            geo = build_geometry(str(folder))
            print(f"[OK] {aid}: góc nghiêng trung bình {geo['roll_abs_avg']:.2f} độ, lớn nhất {geo['roll_abs_max']:.2f} độ, thấy hai mắt ở {geo['from_eyes']}/{geo['frames']} khung, {time.perf_counter() - t0:.1f}s", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[LỖI] {aid}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
