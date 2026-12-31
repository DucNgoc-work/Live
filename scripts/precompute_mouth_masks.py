"""
Tiền tính toán mặt nạ BiSeNet FaceParsing (mode='mouth_chin') thành file nén
data/avatars/<avatar_id>/mouth_masks.npz ([250, 96, 96] uint8) cho đủ 7 nhân vật.
Giúp runtime Wav2Lip trên CPU bám sát đúng đường viền môi + bảo vệ mũi & 20% đường cằm gốc
với chi phí <0.2 ms/frame (0 lần suy luận BiSeNet lúc livestream!).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import cv2
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from avatars.musetalk.utils.face_parsing import FaceParsing

ALL_AVATARS = ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]
MASK_SZ = 96


def _get_w2l_box(coord: list[int], H: int, W: int) -> tuple[int, int, int, int]:
    a, b, cw, ch = [int(v) for v in coord]
    x1, y1, x2, y2 = a, b, a + cw, b + ch
    if x2 > W + 4 or y2 > H + 4 or cw <= 20 or ch <= 20:
        y1, y2, x1, x2 = a, b, cw, ch
    scale = max(0.5, (y2 - y1) / 200.0)
    pb = int(round(10.0 * scale))
    y1 = max(0, min(H - 2, y1))
    y2 = max(y1 + 2, min(H, y2 + pb))
    x1 = max(0, min(W - 2, x1))
    x2 = max(x1 + 2, min(W, x2))
    return y1, y2, x1, x2


def _make_soft_mask(seg_u8: np.ndarray) -> np.ndarray:
    core_bin = (seg_u8 > 127).astype(np.uint8)
    if int(np.count_nonzero(core_bin)) < 20:
        # Dự phòng elip mềm chuẩn nếu 1 khung hiếm hoi không parse được môi
        core_bin = np.zeros((MASK_SZ, MASK_SZ), dtype=np.uint8)
        cv2.ellipse(core_bin, (MASK_SZ // 2, int(MASK_SZ * 0.72)), (int(MASK_SZ * 0.27), int(MASK_SZ * 0.145)), 0, 0, 360, 1, -1)
        core_bin[: int(MASK_SZ * 0.55), :] = 0
        core_bin[int(MASK_SZ * 0.82) :, :] = 0
    alpha = cv2.GaussianBlur(core_bin.astype(np.float32), (7, 7), 0)
    alpha[core_bin > 0] = 1.0
    # Bảo vệ biên 3px
    ramp = np.linspace(0.0, 1.0, 3, dtype=np.float32)
    alpha[:3, :] *= ramp[:, None]
    alpha[-3:, :] *= ramp[::-1, None]
    alpha[:, :3] *= ramp[None, :]
    alpha[:, -3:] *= ramp[None, ::-1]
    return np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)


def main():
    t_all = time.perf_counter()
    print("[BiSeNet] Nạp FaceParsing (79999_iter.pth + resnet18) trên CPU...")
    parser = FaceParsing()
    print(f"[BiSeNet] Sẵn sàng sau {time.perf_counter() - t_all:.1f}s")

    for aid in ALL_AVATARS:
        t0 = time.perf_counter()
        d = ROOT / "data" / "avatars" / aid
        fdir = d / "frames"
        frame_paths = sorted(list(fdir.glob("*.jpg")) + list(fdir.glob("*.png")))
        coords = json.loads((d / "coords.json").read_text(encoding="utf-8"))
        n = len(frame_paths)
        if n == 0 or not coords:
            print(f"[SKIP] {aid}: thiếu frames hoặc coords.json")
            continue

        key_masks: dict[int, np.ndarray] = {}
        key_idxs = sorted(set(list(range(0, n, 2)) + [n - 1]))
        for idx in key_idxs:
            img = cv2.imread(str(frame_paths[idx]))
            if img is None:
                continue
            H, W = img.shape[:2]
            y1, y2, x1, x2 = _get_w2l_box(coords[idx % len(coords)], H, W)
            roi = img[y1:y2, x1:x2]
            pil_rgb = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            seg_pil = parser(pil_rgb, size=(256, 256), mode="mouth_chin")
            if seg_pil is not None:
                seg_u8 = np.array(seg_pil.resize((MASK_SZ, MASK_SZ), Image.BILINEAR), dtype=np.uint8)
            else:
                seg_u8 = np.zeros((MASK_SZ, MASK_SZ), dtype=np.uint8)
            key_masks[idx] = _make_soft_mask(seg_u8)

        # Nội suy khung lẻ mượt mà giữa 2 keyframe liền kề
        keys = sorted(key_masks.keys())
        all_masks = np.zeros((n, MASK_SZ, MASK_SZ), dtype=np.uint8)
        for i in range(n):
            if i in key_masks:
                all_masks[i] = key_masks[i]
            elif i < keys[0]:
                all_masks[i] = key_masks[keys[0]]
            elif i > keys[-1]:
                all_masks[i] = key_masks[keys[-1]]
            else:
                lo = max(k for k in keys if k < i)
                hi = min(k for k in keys if k > i)
                t = (i - lo) / float(hi - lo)
                all_masks[i] = np.clip(
                    np.round(key_masks[lo].astype(np.float32) * (1.0 - t) + key_masks[hi].astype(np.float32) * t),
                    0, 255,
                ).astype(np.uint8)

        out_npz = d / "mouth_masks.npz"
        np.savez_compressed(str(out_npz), masks=all_masks, mode="face_parsing_precomputed")
        cov = float(np.mean(all_masks > 127)) * 100.0
        print(
            f"[OK] {aid:10s} | n={n} keys={len(key_idxs)} cov={cov:.1f}% "
            f"| {out_npz.stat().st_size / 1024:.1f} KB | {time.perf_counter() - t0:.1f}s"
        )

    print(f"\nPRECOMPUTE_MOUTH_MASKS_DONE in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
