"""
Chuẩn bị khung nền cho từng nhân vật, chạy trên CPU:
  - mouth_open.json : độ há miệng gốc của từng khung (landmark PFLD).
  - ref_frames.json : khung tham chiếu cho Wav2Lip, miệng hé vừa phải, không cười và gần tư thế nhất.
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
POSTERS = {"chinh": 150, "mai": 52, "thu": 52, "minhthu": 180, "ngoclinh": 158, "phuongloan": 134}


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


def score_frames(aid: str) -> list[dict]:
    """
    Chấm từng khung làm ảnh nghỉ bằng BiSeNet (không cần landmark): mắt mở, mặt thẳng, miệng khép và không chu,
    không có tay ở nửa dưới ảnh, mặt nét. Trả về danh sách xếp từ tốt tới kém.
    """
    import torch
    from PIL import Image

    from avatars.coords import load_coords
    from avatars.musetalk.utils.face_parsing import FaceParsing

    d = ROOT / "data" / "avatars" / aid
    files = sorted((d / "frames").glob("*.jpg")) or sorted((d / "frames").glob("*.png"))
    boxes = load_coords(str(d), "wav2lip")[0]
    roll_p = d / "face_roll.json"
    roll = json.loads(roll_p.read_text(encoding="utf-8")) if roll_p.is_file() else [0.0] * len(files)
    n = min(len(files), len(boxes))
    parser = FaceParsing()
    dev = next(parser.net.parameters()).device
    rows = []
    # Câu nói chỉ đi trong khoảng này (base_avatar._loop_window), nên ảnh nghỉ cũng phải nằm trong đó
    for i in range(25, n - 25) if n >= 150 else range(n):
        img = cv2.imread(str(files[i]))
        fh, fw = img.shape[:2]
        x, y, w, h = [int(v) for v in boxes[i]]
        side, cx, cy = int(max(w, h) * 1.5), x + w // 2, y + h // 2
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        crop = img[y0 : min(fh, y0 + side), x0 : min(fw, x0 + side)]
        inp = parser.preprocess(Image.fromarray(crop[:, :, ::-1]).resize((512, 512), Image.BILINEAR))[None].to(dev)
        with torch.inference_mode():
            seg = parser.net(inp)[0][0].argmax(0).cpu().numpy()
        face = np.isin(seg, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13))
        nose, lips, xs = np.argwhere(seg == 10), np.argwhere(np.isin(seg, (11, 12, 13))), np.flatnonzero(face.sum(0) > 20)
        if len(nose) < 50 or len(lips) < 50 or xs.size < 50:
            continue
        width = float(xs[-1] - xs[0])
        # Tay: điểm ảnh cùng màu da mặt, nằm dưới cổ
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        skin = np.median(cv2.cvtColor(cv2.resize(crop, (512, 512)), cv2.COLOR_BGR2LAB)[seg == 1].astype(np.float32), axis=0)
        low = lab[min(fh - 1, y + int(h * 1.45)) :, max(0, cx - 2 * w) : cx + 2 * w]
        near = (np.abs(low[:, :, 1] - skin[1]) < 5) & (np.abs(low[:, :, 2] - skin[2]) < 8) & (np.abs(low[:, :, 0] - skin[0]) < 45)
        near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        eye = float(np.isin(seg, (4, 5)).sum()) / width**2
        if (seg == 6).sum() > 500:  # BiSeNet gộp mắt vào kính: đếm điểm tối (tròng đen) trong lòng mắt kính
            pts = np.argwhere(seg == 6)[:, ::-1].astype(np.int32)
            hull = cv2.erode(cv2.fillConvexPoly(np.zeros((512, 512), np.uint8), cv2.convexHull(pts), 1), np.ones((25, 25), np.uint8))
            gray = cv2.cvtColor(cv2.resize(crop, (512, 512)), cv2.COLOR_BGR2GRAY)
            iris = cv2.morphologyEx(((gray < 0.38 * np.median(gray[seg == 1])) & (hull > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            eye = float(iris.sum()) / width**2
        rows.append({
            "i": i,
            "eye": eye,
            "yaw": abs(float(np.median(nose[:, 1]) - xs[0]) / width - 0.5),
            "roll": abs(float(roll[i])) if i < len(roll) else 0.0,
            "open": float((seg == 11).sum()) / width**2,
            "lip_w": float(lips[:, 1].max() - lips[:, 1].min()) / width,
            "hand": float(near.sum()) / float(w * h),
            "sharp": float(cv2.Laplacian(cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()),
        })
    if not rows:
        raise ValueError("không nhận ra khuôn mặt")
    col = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "i"}
    med = {k: max(1e-6, float(np.median(v))) for k, v in col.items()}
    score = (
        -3.0 * np.clip(0.9 - col["eye"] / med["eye"], 0, 1)  # nháy hoặc lim dim
        - 2.5 * col["yaw"] - 0.05 * col["roll"]
        - 40.0 * col["open"]
        - 2.0 * np.clip(1.0 - col["lip_w"] / np.quantile(col["lip_w"], 0.6), 0, 1)  # chu, mím môi
        - 1.5 * np.clip(col["hand"], 0, 0.5)
        + 0.15 * np.clip(col["sharp"] / med["sharp"] - 1.0, -1, 1)
    )
    for r, v in zip(rows, score):
        r["score"] = round(float(v), 4)
    return sorted(rows, key=lambda r: -r["score"])


def build(aid: str, poster: int | None) -> None:
    from avatars.coords import load_coords
    from server.avatar_preview import _thumb_jpeg, make_preview, make_thumb

    d = ROOT / "data" / "avatars" / aid
    files = sorted((d / "frames").glob("*.jpg")) or sorted((d / "frames").glob("*.png"))
    n = len(files)
    if n == 0:
        (d / "thumb.jpg").unlink(missing_ok=True)
        _thumb_jpeg(d)
        print(f"[CẢNH BÁO] {aid}: không có frames/, giữ nguyên preview.jpg và chỉ dựng thumb.jpg")
        return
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
    geo_p = d / "face_geometry.npz"
    if geo_p.is_file():
        with np.load(geo_p) as g:
            if len(g["roll"]) == n:  # cùng tư thế đầu, miệng hé vừa và không cười kéo khóe, để Wav2Lip không chép nụ cười hở răng
                (turn, _, wide), gap, nose, tilt, size = g["mouth"].T, g["mouth_open"], g["nose_y"], g["roll"], boxes[:, 2] / np.median(boxes[:, 2])
                ok = np.flatnonzero((wide <= np.percentile(wide, 55)) & (gap > 0.015) & (gap < 0.065))
                if ok.size:
                    ref = [int(ok[np.argmin(np.abs(turn[ok] - turn[i]) / 2 + np.abs(nose[ok] - nose[i]) / 3 + np.abs(tilt[ok] - tilt[i]) / 8
                                            + np.abs(size[ok] - size[i]) * 8 + 0.01 * np.abs(ok - i))]) for i in range(n)]
    (d / "ref_frames.json").write_text(json.dumps({"ref": ref}), encoding="utf-8")

    if poster is None:
        poster = score_frames(aid)[0]["i"]
    preview = d / "preview.jpg"
    if preview.is_file() and not (d / "preview.jpg.bak").exists():
        shutil.copy2(preview, d / "preview.jpg.bak")
    frame = cv2.imread(str(files[poster]))
    cv2.imwrite(str(preview), make_preview(frame, boxes[poster]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(d / "thumb.jpg"), make_thumb(frame, boxes[poster]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    (d / "idle_indices.json").write_text(json.dumps([poster]), encoding="utf-8")
    print(f"[OK] {aid}: {n} khung, preview = khung {poster} (há {op[poster]:.3f}, nghiêng {roll[poster]:.1f} độ), {len(set(ref))} khung tham chiếu")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--poster", type=int)
    a = ap.parse_args()
    for aid in a.ids or sorted(POSTERS):
        build(aid, a.poster if a.poster is not None else POSTERS.get(aid))
