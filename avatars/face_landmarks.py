"""Tính tọa độ Ultralight và MuseTalk từ landmark SCRFD + PFLD có sẵn trong models/ (chạy được trên CPU).

Bản gốc của MuseTalk cần mmpose hoặc face_recognition; cả hai đều không cài được gọn trên Windows,
nên ở đây dựng lại đúng quy ước khung của họ từ landmark của PFLD.
"""
from __future__ import annotations

import cv2
import numpy as np

# Chỉ số trong bộ 110 điểm của PFLD
FACE_LEFT, FACE_RIGHT, NOSE_BASE = 1, 31, 52


def detect_landmarks(frame_paths: list[str], stride: int = 2) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{chỉ số khung: (110 điểm mặt, 5 điểm SCRFD: 2 mắt, mũi, 2 khóe miệng)}"""
    from avatars.ultralight.face_detect_utils.get_landmark import Landmark

    lm = Landmark()
    keys = sorted({*range(0, len(frame_paths), max(1, stride)), len(frame_paths) - 1})
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in keys:
        img = cv2.imread(frame_paths[i])
        if img is None:
            continue
        bboxes, indices, kps = lm.det_net.detect(img)
        if len(indices) == 0:
            continue
        pts, ox, oy = lm.detect_frame(img)
        if pts is None or len(pts) <= NOSE_BASE:
            continue
        # detect_frame dùng mặt đầu tiên trong indices
        out[i] = (pts.astype(np.float32) + np.float32([ox, oy]), np.asarray(kps[int(indices[0])], np.float32).reshape(-1, 2))
    return out


def ultralight_box(pts: np.ndarray) -> list[float]:
    """Khung vuông cạnh bằng bề ngang mặt, mép trên ở chân mũi (giống training/ultralight/prepare_dataset.py)."""
    x1, x2, y1 = pts[FACE_LEFT][0], pts[FACE_RIGHT][0], pts[NOSE_BASE][1]
    return [float(x1), float(y1), float(x2 - x1), float(x2 - x1)]


def musetalk_box(pts: np.ndarray, kps: np.ndarray) -> list[float]:
    """MuseTalk: mép dưới ở cằm, tâm dọc ở điểm 29 của bộ 68 điểm (2/3 đoạn từ mắt tới đầu mũi)."""
    eyes_y = float((kps[0][1] + kps[1][1]) / 2.0)
    half_y = eyes_y + (float(kps[2][1]) - eyes_y) * 2.0 / 3.0
    chin = float(pts[:, 1].max())
    top = max(0.0, half_y - (chin - half_y))
    x1, x2 = float(pts[:, 0].min()), float(pts[:, 0].max())
    return [x1, top, x2 - x1, chin - top]


def fill_and_smooth(n: int, keyed: dict[int, list[float]], fw: int, fh: int, square: bool) -> list[list[int]]:
    """Nội suy các khung bỏ qua, lọc trung vị + EMA hai chiều, giới hạn trong ảnh."""
    ks = sorted(keyed)
    arr = np.stack([np.interp(np.arange(n), ks, [keyed[k][c] for k in ks]) for c in range(4)], axis=1)
    pad = np.pad(arr, ((2, 2), (0, 0)), mode="edge")
    arr = np.median(np.stack([pad[i:i + n] for i in range(5)]), axis=0)
    fwd, bwd = arr.copy(), arr.copy()
    for i in range(1, n):
        fwd[i] = 0.5 * arr[i] + 0.5 * fwd[i - 1]
    for i in range(n - 2, -1, -1):
        bwd[i] = 0.5 * arr[i] + 0.5 * bwd[i + 1]
    out = []
    for x, y, w, h in (fwd + bwd) / 2.0:
        if square:
            w = h = min((w + h) / 2.0, fw, fh)
            x, y = min(max(0.0, x), fw - w), min(max(0.0, y), fh - h)
        x1, y1 = int(round(max(0.0, x))), int(round(max(0.0, y)))
        x2, y2 = int(round(min(fw, x + w))), int(round(min(fh, y + h)))
        out.append([x1, y1, max(2, x2 - x1), max(2, y2 - y1)])
    return out


def build_coords(frame_paths: list[str], models: tuple[str, ...] = ("ultralight", "musetalk")) -> dict[str, list[list[int]]]:
    if not frame_paths:
        raise ValueError("Không có khung hình nào.")
    lms = detect_landmarks(frame_paths)
    if len(lms) < max(1, len(frame_paths) // 8):
        raise ValueError(f"Chỉ nhận ra khuôn mặt ở {len(lms)} khung, không đủ để dựng tọa độ.")
    fh, fw = cv2.imread(frame_paths[0]).shape[:2]
    fn = {"ultralight": lambda p, k: ultralight_box(p), "musetalk": musetalk_box}
    return {
        m: fill_and_smooth(len(frame_paths), {i: fn[m](p, k) for i, (p, k) in lms.items()}, fw, fh, m == "ultralight")
        for m in models
    }


# ---------- hình học khuôn mặt từ BiSeNet (models/face-parse-bisent) ----------
# Dùng cho căn thẳng góc nghiêng, mặt nạ theo hàm và đo khẩu hình. Không cần tệp landmark nào khác.

GEO_FILE = "face_geometry.npz"
GEO_VERSION = 1
GEO_PARSE = 512
GEO_SIZE = 192
GEO_SIDE = 1.5  # cạnh ô vuông quanh mặt, theo chiều cao hộp mặt Wav2Lip
_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)  # da, mày, mắt, kính, mũi, miệng, môi
_LIPS = (11, 12, 13)
_parser = None


def _face_parser():
    global _parser
    if _parser is None:
        from avatars.musetalk.utils.face_parsing import FaceParsing

        _parser = FaceParsing()
    return _parser


def release_face_parser() -> None:
    global _parser
    _parser = None


def geometry_square(coord) -> tuple[float, float, float]:
    """(x trái, y trên, cạnh) của ô vuông quanh mặt từ tọa độ Wav2Lip [x, y, w, h]; được phép tràn khỏi ảnh."""
    x, y, w, h = [float(v) for v in coord]
    side = GEO_SIDE * h
    return x + w / 2.0 - side / 2.0, y + h / 2.0 - side / 2.0, side


def _square_crop(img: np.ndarray, sq, size: int) -> np.ndarray:
    x, y, side = sq
    k = size / side
    return cv2.warpAffine(img, np.float32([[k, 0, -x * k], [0, k, -y * k]]), (size, size), flags=cv2.INTER_LINEAR if k > 0.7 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def parse_faces(images: list[np.ndarray], coords: list, batch: int = 8) -> list[np.ndarray]:
    """Bản đồ lớp BiSeNet 512x512 của ô vuông quanh mặt ở từng khung."""
    import torch

    from utils.device import get_device

    net, dev = _face_parser().net, get_device()
    mean, std = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
    out: list[np.ndarray] = []
    for s in range(0, len(images), batch):
        x = np.stack([
            (_square_crop(im, geometry_square(c), GEO_PARSE)[:, :, ::-1].astype(np.float32) / 255.0 - mean) / std
            for im, c in zip(images[s:s + batch], coords[s:s + batch])
        ]).transpose(0, 3, 1, 2)
        with torch.inference_mode():
            seg = net(torch.from_numpy(np.ascontiguousarray(x)).to(dev))[0].argmax(1).cpu().numpy()
        out.extend(seg.astype(np.uint8))
    return out


def _main_blob(mask: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return mask & (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())) if n > 2 else mask


def measure_face(seg: np.ndarray, roll: float | None = None) -> dict:
    """
    Số đo của một khung, đơn vị điểm ảnh của ô 512. roll: góc đường nối hai mắt (độ, dương = mắt phải ảnh thấp hơn);
    mouth_tilt: góc hai khóe miệng; open: độ cao khoang miệng ở giữa môi; đo sau khi xoay thẳng theo roll. NaN nếu không thấy.
    """
    out = {"roll": np.nan, "mouth_tilt": np.nan, "open": np.nan, "nose_y": np.nan, "mouth": (np.nan, np.nan, np.nan)}
    eyes = sorted((tuple(np.argwhere(_main_blob(seg == c)).mean(0)[::-1]) for c in (4, 5) if np.count_nonzero(seg == c) > 40))
    if len(eyes) == 2 and eyes[1][0] - eyes[0][0] > 40:
        out["roll"] = float(np.degrees(np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])))
    ang = out["roll"] if roll is None else float(roll)
    lips = _main_blob(np.isin(seg, _LIPS))
    if np.isnan(ang) or np.count_nonzero(lips) < 200:
        return out
    t = np.radians(ang)
    ca, sa = np.cos(t), np.sin(t)

    def upright(mask):
        yx = np.argwhere(mask).astype(np.float32) - GEO_PARSE / 2.0
        return yx[:, 1] * ca + yx[:, 0] * sa, -yx[:, 1] * sa + yx[:, 0] * ca

    u, v = upright(lips)
    w = float(u.max() - u.min())
    left, right = u < u.min() + 0.04 * w, u > u.max() - 0.04 * w
    out["mouth_tilt"] = ang + float(np.degrees(np.arctan2(v[right].mean() - v[left].mean(), u[right].mean() - u[left].mean())))
    cu = float((u.max() + u.min()) / 2.0)
    out["mouth"] = (cu, float((v.max() + v.min()) / 2.0), w)
    inner = seg == 11
    out["open"] = 0.0
    if np.count_nonzero(inner) > 10:
        iu, iv = upright(inner)
        mid = np.abs(iu - cu) < 0.15 * w
        if mid.any():
            out["open"] = float(np.count_nonzero(mid)) / max(1.0, 0.30 * w)
    nose = seg == 10
    if np.count_nonzero(nose) > 200:
        out["nose_y"] = float(np.percentile(upright(nose)[1], 98))
    return out


def smooth_zero_phase(v: np.ndarray, window: int = 11) -> np.ndarray:
    """Lọc trung vị 3 rồi Savitzky-Golay bậc 2 theo trục thời gian: bớt rung mà không trễ pha."""
    from scipy.signal import savgol_filter

    v = np.asarray(v, dtype=np.float64)
    if len(v) < window:
        return v
    pad = np.concatenate([v[:1], v, v[-1:]])
    med = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
    return savgol_filter(med, window, 2, axis=0, mode="nearest")


def _fill_nan(v: np.ndarray) -> np.ndarray:
    good = np.flatnonzero(~np.isnan(v))
    if good.size < max(1, len(v) // 4):
        raise ValueError("không nhận ra đủ khuôn mặt")
    return np.interp(np.arange(len(v)), good, v[good])


def build_geometry(avatar_dir: str) -> dict:
    """Tính và ghi face_geometry.npz: góc nghiêng, đầu mũi, tâm miệng, vùng mặt và vùng môi của mọi khung."""
    import glob
    import json
    import os

    from avatars.coords import load_coords

    paths = sorted(p for e in ("*.jpg", "*.png") for p in glob.glob(os.path.join(avatar_dir, "frames", e)))
    coords, _ = load_coords(avatar_dir, "wav2lip")
    if not paths or len(paths) != len(coords):
        raise ValueError(f"cần frames/ khớp tọa độ, đang có {len(paths)} khung và {len(coords)} tọa độ")
    # Kính che mắt thì BiSeNet không tách được hai mắt, khi đó lấy góc đã đo bằng SCRFD lúc dựng nhân vật
    try:
        with open(os.path.join(avatar_dir, "face_roll.json"), "r", encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = []
    old = old if len(old) == len(paths) else None
    rows, face, lips, from_eyes = [], [], [], 0
    for s in range(0, len(paths), 16):
        imgs = [cv2.imread(p) for p in paths[s:s + 16]]
        for seg in parse_faces(imgs, coords[s:s + 16]):
            m = measure_face(seg)
            from_eyes += int(not np.isnan(m["roll"]))
            if old is not None and np.isnan(m["roll"]):
                m = measure_face(seg, old[len(rows)])
                m["roll"] = float(old[len(rows)])
            rows.append([m["roll"], m["mouth_tilt"], m["open"], m["nose_y"], *m["mouth"]])
            small = lambda b: cv2.resize(b.astype(np.uint8) * 255, (GEO_SIZE, GEO_SIZE), interpolation=cv2.INTER_AREA)
            face.append(small(_main_blob(np.isin(seg, _FACE_CLASSES))))
            lips.append(small(_main_blob(np.isin(seg, _LIPS))))
    a = np.array(rows, dtype=np.float64)
    a = np.stack([_fill_nan(a[:, c]) for c in range(a.shape[1])], axis=1)
    k = GEO_SIZE / GEO_PARSE
    roll = smooth_zero_phase(a[:, 0])
    out, tmp = os.path.join(avatar_dir, GEO_FILE), os.path.join(avatar_dir, "face_geometry_tmp.npz")
    np.savez_compressed(
        tmp, version=GEO_VERSION, roll=roll.astype(np.float32), mouth_tilt=a[:, 1].astype(np.float32),
        mouth_open=(a[:, 2] / GEO_PARSE * GEO_SIDE).astype(np.float32),  # theo chiều cao khuôn mặt
        nose_y=(smooth_zero_phase(a[:, 3]) * k).astype(np.float32), mouth=(smooth_zero_phase(a[:, 4:7], 7) * k).astype(np.float32),
        face=np.stack(face), lips=np.stack(lips), coords=np.asarray(coords, np.int32),
    )
    os.replace(tmp, out)
    return {"frames": len(paths), "roll_abs_avg": float(np.abs(roll).mean()), "roll_abs_max": float(np.abs(roll).max()), "from_eyes": from_eyes, "path": out}
