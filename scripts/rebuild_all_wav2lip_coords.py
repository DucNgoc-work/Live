"""
Sao lưu coords.json (coords.json.bak, hoặc coords.json.bak_<ngày giờ> nếu đã có bản .bak) và dựng lại đồng bộ coords.json ([x, y, w, h])
chuẩn S3FD (scale 640px, stride=2, lọc trung vị + EMA hai chiều)
+ face_roll.json (góc nghiêng đầu để xoay thẳng mặt trước khi đưa vào Wav2Lip)
cho toàn bộ 7 nhân vật trên CPU an toàn.
Đồng thời xóa cache .mp4 cũ (data/muxed_cache/*.mp4 và idle_closed.mp4).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import cv2
import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from avatars.coords import save_coords
from avatars.wav2lip.genavatar import _try_load_s3fd, compute_face_rolls, compute_smooth_coords_for_frames

AVATARS = sys.argv[1:] or ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]


def _box_stats(coords: list[list[int]], W: int, H: int) -> tuple[float, float, float, int]:
    if not coords:
        return 0.0, 0.0, 0.0, 0
    arr = np.asarray(coords, dtype=np.float32)
    ws = arr[:, 2]
    hs = arr[:, 3]
    jitter = float(np.mean(np.abs(np.diff(arr, axis=0)))) if len(arr) > 1 else 0.0
    oob = int(np.sum((arr[:, 0] < 0) | (arr[:, 1] < 0) | ((arr[:, 0] + arr[:, 2]) > W) | ((arr[:, 1] + arr[:, 3]) > H)))
    return float(ws.mean()), float(hs.mean()), jitter, oob


def main():
    t_all = time.perf_counter()
    s3fd_pack = _try_load_s3fd()
    if s3fd_pack is None:
        raise RuntimeError("Không nạp được models/s3fd.pth để rebuild coords.json!")
    print("[S3FD] Đã nạp models/s3fd.pth trên CPU (scale=640px, stride=2, trung vị + EMA hai chiều).")

    results = []
    for aid in AVATARS:
        t0 = time.perf_counter()
        d = ROOT / "data" / "avatars" / aid
        fdir = d / "frames"
        frame_paths = sorted(str(p) for p in list(fdir.glob("*.jpg")) + list(fdir.glob("*.png")))
        if not frame_paths:
            print(f"[SKIP] {aid}: không có frames/")
            continue
        im0 = cv2.imread(frame_paths[0])
        H, W = im0.shape[:2]

        coords_json = d / "coords.json"
        coords_bak = d / "coords.json.bak"
        old_coords = json.loads(coords_json.read_text(encoding="utf-8")) if coords_json.is_file() else []
        old_w, old_h, old_jit, old_oob = _box_stats(old_coords, W, H)
        if coords_json.is_file() and not coords_bak.is_file():
            shutil.copy2(coords_json, coords_bak)
        elif coords_json.is_file():
            # Không ghi đè bản sao lưu cũ hơn
            shutil.copy2(coords_json, d / f"coords.json.bak_{time.strftime('%Y%m%d_%H%M%S')}")

        new_coords = compute_smooth_coords_for_frames(frame_paths, s3fd_pack=s3fd_pack, stride=2)
        # Clamp cứng biên 0..W, 0..H
        clamped: list[list[int]] = []
        for x, y, w, h in new_coords:
            x1 = max(0, min(W - 2, int(x)))
            y1 = max(0, min(H - 2, int(y)))
            x2 = max(x1 + 2, min(W, int(x + w)))
            y2 = max(y1 + 2, min(H, int(y + h)))
            clamped.append([x1, y1, x2 - x1, y2 - y1])

        new_w, new_h, new_jit, new_oob = _box_stats(clamped, W, H)
        coords_json.write_text(json.dumps(clamped), encoding="utf-8")
        save_coords(str(d), "wav2lip", clamped)

        rolls = compute_face_rolls(frame_paths)
        (d / "face_roll.json").write_text(json.dumps(rolls), encoding="utf-8")
        roll_txt = f"{min(rolls):.1f}..{max(rolls):.1f}" if rolls else "n/a"

        # Không đụng coords.pkl: tệp đó thuộc quy ước landmark của Ultralight, không dùng chéo với Wav2Lip.

        dt = time.perf_counter() - t0
        print(
            f"[OK] {aid:10s} | {W}x{H} n={len(clamped)} | old={old_w:.1f}x{old_h:.1f} jit={old_jit:.2f} oob={old_oob} "
            f"-> new={new_w:.1f}x{new_h:.1f} jit={new_jit:.2f} oob={new_oob} | roll={roll_txt} | {dt:.1f}s", flush=True
        )
        results.append({
            "avatar_id": aid,
            "res": f"{W}x{H}",
            "num_frames": len(clamped),
            "avg_bbox_px": f"{new_w:.0f}x{new_h:.0f}",
            "old_jitter": round(old_jit, 2),
            "new_jitter": round(new_jit, 2),
            "oob": new_oob,
            "rebuilt": True,
        })

    # Xóa cache .mp4 cũ và idle_closed.mp4 cũ
    removed_mux = 0
    cache_dir = ROOT / "data" / "muxed_cache"
    if cache_dir.is_dir():
        for p in cache_dir.glob("*.mp4"):
            try:
                p.unlink()
                removed_mux += 1
            except OSError:
                pass
    removed_idle = 0
    for aid in AVATARS:
        ip = ROOT / "data" / "avatars" / aid / "idle_closed.mp4"
        if ip.is_file():
            try:
                ip.unlink()
                removed_idle += 1
            except OSError:
                pass

    (ROOT / "debug_wav2lip").mkdir(parents=True, exist_ok=True)
    (ROOT / "debug_wav2lip" / "coords_rebuild_stats.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nREBUILD_DONE in {time.perf_counter() - t_all:.1f}s | cleared muxed_cache={removed_mux}, idle_closed={removed_idle}")


if __name__ == "__main__":
    main()
