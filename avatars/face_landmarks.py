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
