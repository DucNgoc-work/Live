"""
Chuẩn bị khung nền cho từng nhân vật, chạy trên CPU:
  - mouth_open.json : độ há miệng gốc của từng khung (landmark PFLD).
  - ref_frames.json : khung tham chiếu cho Wav2Lip, miệng hé vừa phải và gần tư thế nhất.
  - preview.jpg     : lấy thẳng từ một khung khép miệng của chính video; idle_indices.json bắt đầu bằng khung đó.
Dùng: python scripts/build_sentence_frames.py [avatar_id ...] [--poster 78]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
cv2.setNumThreads(1)

# Khung khép miệng, mở mắt, mặt nhìn thẳng, đã xem bằng mắt
POSTERS = {"chinh": 78, "mai": 219, "thu": 219, "minhthu": 96, "ngoclinh": 148, "phuongloan": 94, "tam": 63}


def mouth_open(files: list[Path]) -> np.ndarray:
    import torch

    torch.set_num_threads(2)
    from avatars.ultralight.face_detect_utils.get_landmark import Landmark

    lm, out = Landmark(), []
    for f in files:
        p, _, _ = lm.detect_frame(cv2.imread(str(f)))
        ok = p is not None and len(p) >= 110
        # 104/108: giữa mép trong môi trên/dưới; 52-60: sống mũi, dùng làm thước đo
        out.append(max(0.0, float(p[108][1] - p[104][1])) / max(20.0, 3.0 * float(np.linalg.norm(p[60] - p[52]))) if ok else np.nan)
    v = np.array(out)
    good = np.flatnonzero(~np.isnan(v))
    if good.size < len(v) // 4:
        raise ValueError("không nhận ra đủ khuôn mặt")
    return np.interp(np.arange(len(v)), good, v[good])


def build(aid: str, poster: int | None) -> None:
    from avatars.coords import load_coords

    d = ROOT / "data" / "avatars" / aid
    files = sorted((d / "frames").glob("*.jpg")) or sorted((d / "frames").glob("*.png"))
    n = len(files)
    mo = d / "mouth_open.json"
    op = np.array(json.loads(mo.read_text(encoding="utf-8"))) if mo.is_file() else np.zeros(0)
    if len(op) != n:
        op = mouth_open(files)
        mo.write_text(json.dumps([round(float(v), 4) for v in op]), encoding="utf-8")
    boxes = np.array(load_coords(str(d), "wav2lip")[0], dtype=np.float32)
    roll_p = d / "face_roll.json"
    roll = np.array(json.loads(roll_p.read_text(encoding="utf-8"))) if roll_p.is_file() else np.zeros(n)

    mid = np.flatnonzero((op >= np.quantile(op, 0.35)) & (op <= np.quantile(op, 0.55)))
    ref = [int(mid[np.argmin(np.abs(boxes[mid, 3] - boxes[i, 3]) / 10 + np.abs(roll[mid] - roll[i]) + 0.02 * np.abs(mid - i))]) for i in range(n)]
    (d / "ref_frames.json").write_text(json.dumps({"ref": ref}), encoding="utf-8")

    if poster is None:
        ids = np.arange(min(30, n // 4), n - min(30, n // 4))
        poster = int(ids[np.argmin(op[ids] * 6 + np.abs(roll[ids]) / 20)])
    preview = d / "preview.jpg"
    if preview.is_file() and not (d / "preview.jpg.bak").exists():
        shutil.copy2(preview, d / "preview.jpg.bak")
    cv2.imwrite(str(preview), cv2.imread(str(files[poster])), [cv2.IMWRITE_JPEG_QUALITY, 95])
    (d / "idle_indices.json").write_text(json.dumps([poster]), encoding="utf-8")
    print(f"[OK] {aid}: {n} khung, preview = khung {poster} (há {op[poster]:.3f}, nghiêng {roll[poster]:.1f} độ), {len(set(ref))} khung tham chiếu")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--poster", type=int)
    a = ap.parse_args()
    for aid in a.ids or sorted(POSTERS):
        build(aid, a.poster if a.poster is not None else POSTERS.get(aid))
