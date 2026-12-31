"""Kiểm tra toàn bộ nguồn dữ liệu nhân vật và lọc lại idle_indices.json riêng cho từng người.

Tiêu chí chọn khung nghỉ (idle_indices.json):
- Miệng khép tự nhiên (openness < 0.08 từ mouth_geom.npz)
- Mặt nhìn thẳng (|góc nghiêng đầu| <= 8.5°, tự nới lên 10° / 12° nếu không đủ chuỗi >= 6 khung)
- Mắt mở (điểm tương phản / biên vùng mắt cao hơn ngưỡng p20 của chính nhân vật để tránh khung nhắm mắt)

Chạy:
  venv\\Scripts\\python.exe scripts\\check_avatar_sources.py
"""
import glob
import hashlib
import json
import os
import sys
import wave

import av
import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.avatar_prep import compute_face_yxyx

EXPECTED_AVATARS = ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]


def _sha1_short(path: str) -> str:
    if not os.path.isfile(path):
        return "-"
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:10]


def _longest_run(idxs: list[int]) -> tuple[int, int]:
    best, start, prev = (0, 0), None, None
    for i in sorted(set(idxs)) + [None]:
        if i is not None and start is None:
            start = prev = i
        elif i is not None and i == prev + 1:
            prev = i
        elif start is not None:
            if prev - start + 1 > best[1] - best[0] + 1:
                best = (start, prev)
            start = prev = i
    return best


def _eye_open_scores(frames_dir: str, coords: list[list[int]]) -> np.ndarray:
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    scores = np.zeros(len(paths), dtype=np.float32)
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            continue
        y1, y2, x1, x2 = compute_face_yxyx(coords[i] if i < len(coords) else None, img.shape[:2])
        fh, fw = y2 - y1, x2 - x1
        ey1, ey2 = y1 + int(fh * 0.24), y1 + int(fh * 0.44)
        ex1, ex2 = x1 + int(fw * 0.14), x1 + int(fw * 0.86)
        roi = img[max(0, ey1):min(img.shape[0], ey2), max(0, ex1):min(img.shape[1], ex2)]
        if roi.size == 0:
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Vùng mắt mở có biến thiên dọc & Laplacian cao hơn khung nhắm mắt
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        scores[i] = float(np.mean(np.abs(gy)))
    return scores


def _inspect_ultralight(avatar_id: str) -> str:
    p = os.path.join("models", "ultralight", f"{avatar_id}.pth")
    if not os.path.isfile(p):
        return "thiếu"
    sz_mb = os.path.getsize(p) / (1024.0 * 1024.0)
    try:
        import torch

        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "epoch" in obj:
            return f"có ({sz_mb:.1f} MB, epoch={obj['epoch']})"
        n_keys = len(obj) if isinstance(obj, dict) else 0
        return f"có ({sz_mb:.1f} MB, {n_keys} keys, không lưu epoch)"
    except Exception as exc:
        return f"lỗi ({exc})"


def audit_avatar(avatar_id: str) -> dict:
    dp = os.path.join("data", "avatars", avatar_id)
    if not os.path.isdir(dp):
        return {"id": avatar_id, "exists": False}

    src = os.path.join(dp, "source.mp4")
    vid_info = "thiếu"
    if os.path.isfile(src):
        c = av.open(src)
        vs = c.streams.video[0]
        vid_info = f"{vs.width}x{vs.height}@{float(vs.average_rate):.1f}fps"
        c.close()

    ref_wav = os.path.join(dp, "ref.wav")
    wav_info = "thiếu"
    if os.path.isfile(ref_wav):
        with wave.open(ref_wav, "rb") as w:
            wav_info = f"{w.getnchannels()}ch/{w.getframerate()}Hz/{w.getnframes()/w.getframerate():.1f}s"

    ref_txt = os.path.join(dp, "ref_text.txt")
    txt_len = len(open(ref_txt, "r", encoding="utf-8").read().strip()) if os.path.isfile(ref_txt) else 0

    coords_p = os.path.join(dp, "coords.json")
    coords = json.load(open(coords_p, "r", encoding="utf-8")) if os.path.isfile(coords_p) else []
    mg_p = os.path.join(dp, "mouth_geom.npz")
    lat_p = os.path.join(dp, "latents.pt")

    idle_summary = "thiếu mouth_geom"
    if os.path.isfile(mg_p):
        z = np.load(mg_p)
        op = np.convolve(np.pad(z["openness"].astype(np.float32), 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        al = z["align"].astype(np.float32)
        tilts = np.degrees(np.arctan2(al[:, 0, 1], al[:, 0, 0]))
        eye_scores = _eye_open_scores(os.path.join(dp, "frames"), coords)
        eye_thr = float(np.percentile(eye_scores, 20)) if eye_scores.size else 0.0

        chosen: list[int] = []
        used_cap = 0.0
        for cap in (8.5, 10.0, 12.0, 18.0):
            cand = [
                int(i)
                for i in range(len(op))
                if op[i] < 0.08 and abs(tilts[i]) <= cap and (i >= eye_scores.size or eye_scores[i] >= eye_thr)
            ]
            best = _longest_run(cand)
            if best[1] - best[0] + 1 >= 6:
                chosen, used_cap = cand, cap
                break
        if not chosen:
            for cap in (8.5, 10.0, 12.0, 18.0):
                cand = [int(i) for i in range(len(op)) if op[i] < 0.08 and abs(tilts[i]) <= cap]
                best = _longest_run(cand)
                if best[1] - best[0] + 1 >= 6:
                    chosen, used_cap = cand, cap
                    break
        if not chosen:
            chosen = [int(i) for i in np.where(op <= np.percentile(op, 25))[0]]
            used_cap = 99.0

        best = _longest_run(chosen)
        a, b = best
        with open(os.path.join(dp, "idle_indices.json"), "w", encoding="utf-8") as f:
            json.dump(chosen, f)
        idle_summary = (
            f"range=({a},{b}) len={b - a + 1} cap={used_cap:.1f}° "
            f"max_open={op[a:b + 1].max():.3f} max_tilt={np.abs(tilts[a:b + 1]).max():.1f}°"
        )

        # Tính độ dao động kích thước mặt (w_span) và tìm cửa sổ hội thoại ổn định nhất (best_talk_range.json)
        n = len(op)
        widths = np.zeros(n, dtype=np.float32)
        frames_dir = os.path.join(dp, "frames")
        sample_img = None
        for ext in ("*.jpg", "*.png"):
            found = sorted(glob.glob(os.path.join(frames_dir, ext)))
            if found:
                sample_img = cv2.imread(found[0])
                break
        frame_hw = sample_img.shape[:2] if sample_img is not None else (540, 960)
        for i in range(n):
            _, _, x1, x2 = compute_face_yxyx(coords[i] if i < len(coords) else None, frame_hw)
            widths[i] = float(max(1, x2 - x1))
        full_w_span = float(widths.max() - widths.min()) if n > 0 else 0.0
        zoom_warn = full_w_span > 70.0

        best_score = float("inf")
        best_win = (0, max(0, n - 1))
        best_w_span = full_w_span
        if n >= 45:
            win_lens = sorted({min(n, 90), min(n, 75), min(n, 60), min(n, 45)}, reverse=True)
            for L in win_lens:
                step = 2
                for s in range(0, n - L + 1, step):
                    e = s + L - 1
                    w_seg = widths[s:e + 1]
                    t_seg = np.abs(tilts[s:e + 1])
                    o_seg = op[s:e + 1]
                    eye_seg = eye_scores[s:e + 1] if eye_scores.size >= e + 1 else np.full(L, eye_thr + 1.0)

                    w_span = float(w_seg.max() - w_seg.min())
                    tilt_mean = float(t_seg.mean())
                    tilt_bad = float((t_seg > 12.0).mean())
                    eye_bad = float((eye_seg < eye_thr).mean())
                    laugh_bad = float((o_seg > 0.22).mean())

                    # Ưu tiên cửa sổ giao hoặc gần idle_range để chuyển nghỉ<->nói không bị nhảy
                    ov = max(0, min(e, b) - max(s, a) + 1)
                    gap = max(0, max(s - b, a - e))
                    idle_bonus = -12.0 * (ov / float(max(1, b - a + 1))) + min(gap, 60) * 0.15
                    len_bonus = -0.10 * float(L)

                    score = (
                        w_span * 1.4
                        + tilt_mean * 2.5
                        + tilt_bad * 45.0
                        + eye_bad * 35.0
                        + laugh_bad * 40.0
                        + idle_bonus
                        + len_bonus
                    )
                    if score < best_score:
                        best_score = score
                        best_win = (int(s), int(e))
                        best_w_span = w_span

        ta, tb = best_win
        talk_meta = {
            "start": ta,
            "end": tb,
            "length": int(tb - ta + 1),
            "w_span": round(best_w_span, 2),
            "full_w_span": round(full_w_span, 2),
            "zoom_warn": bool(zoom_warn),
        }
        with open(os.path.join(dp, "best_talk_range.json"), "w", encoding="utf-8") as f:
            json.dump(talk_meta, f, ensure_ascii=False, indent=2)
    else:
        full_w_span = 0.0
        zoom_warn = False
        talk_meta = None

    return {
        "id": avatar_id,
        "exists": True,
        "video": vid_info,
        "wav": wav_info,
        "wav_sha": _sha1_short(ref_wav),
        "txt_chars": txt_len,
        "coords_sha": _sha1_short(coords_p),
        "latents": os.path.isfile(lat_p),
        "idle": idle_summary,
        "talk": talk_meta,
        "w_span": full_w_span,
        "zoom_warn": zoom_warn,
        "ultralight": _inspect_ultralight(avatar_id),
    }


def main():
    print(f"{'Avatar':11s} {'Video':19s} {'ref.wav':17s} {'txt':>4s} {'coords':10s} {'lat':>3s} {'w_span':>7s} {'Ultralight'}")
    print("-" * 108)
    for aid in EXPECTED_AVATARS:
        r = audit_avatar(aid)
        if not r["exists"]:
            print(f"{aid:11s} (không có thư mục data/avatars/{aid}/)")
            continue
        warn = " [ZOOM!]" if r["zoom_warn"] else ""
        print(
            f"{aid:11s} {r['video']:19s} {r['wav']:17s} {r['txt_chars']:4d} "
            f"{r['coords_sha']:10s} {'OK' if r['latents'] else '-':>3s} {r['w_span']:6.1f}p {r['ultralight']}{warn}"
        )
        print(f"            idle_indices.json: {r['idle']}")
        if r["talk"]:
            tm = r["talk"]
            print(
                f"            best_talk_range.json: ({tm['start']},{tm['end']}) len={tm['length']} "
                f"win_w_span={tm['w_span']:.1f}px full_w_span={tm['full_w_span']:.1f}px"
                + ("  [CẢNH BÁO ZOOM > 70px]" if tm["zoom_warn"] else "")
            )


if __name__ == "__main__":
    main()
