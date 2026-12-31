"""
Mặt nạ môi động cho Wav2Lip, tính trước bằng BiSeNet (models/face-parse-bisent) và lưu ở
data/avatars/<id>/mouth_masks.npz:
  - masks [N, 128, 128] uint8: alpha dán miệng (lõi 255, viền mềm).
  - lips  [N, 128, 128] uint8: vùng môi + răng GỐC (bao lồi), để biết chỗ nào là da.

Mặt nạ phải phủ hết môi và răng gốc. Bản cũ phân vùng ở 256px nên hay thủng đúng hàng răng,
khiến răng của video gốc lộ xuyên qua khẩu hình mới.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from avatars.coords import load_coords
from utils.avatar_profiles import DEFAULTS, get_profile
from utils.device import has_cuda

MASK_SIZE = 128
PARSE_SIZE = 384
MASK_MODE = "face_parsing_hull_v2"
_LIP_CLASSES = (11, 12, 13)  # khoang miệng/răng, môi trên, môi dưới


def wav2lip_box(coord, frame_h: int, frame_w: int, pads=(0, 10, 0, 0)) -> tuple[int, int, int, int]:
    """coords.json [x, y, w, h] + pads [trên, dưới, trái, phải] (tính cho mặt cao 200px) -> (y1, y2, x1, x2)."""
    x, y, w, h = [int(v) for v in coord]
    scale = max(0.5, h / 200.0)
    pt, pb, pl, pr = [int(round(float(v) * scale)) for v in pads]
    y1 = max(0, min(frame_h - 2, y - pt))
    y2 = max(y1 + 2, min(frame_h, y + h + pb))
    x1 = max(0, min(frame_w - 2, x - pl))
    x2 = max(x1 + 2, min(frame_w, x + w + pr))
    return y1, y2, x1, x2


def make_alpha(lip_hull: np.ndarray | None, size: int = MASK_SIZE, profile: dict | None = None, nose_y: float = 0.0) -> np.ndarray:
    """
    Lõi alpha = 1.0 gồm bao lồi môi gốc (nới nhẹ) và elip quanh tâm miệng
    (rx, ry theo hộp mặt), viền GaussianBlur, mờ dần ở đáy. Nửa trên elip có bán kính riêng để không trùm lên mũi.
    Phía trên y_top_clip và đầu mũi (nose_y, tỉ lệ theo hộp) alpha luôn bằng 0.
    Thông số lấy từ data/avatar_profiles.json.
    """
    pf = {**DEFAULTS, **(profile or {})}
    blur = int(pf["feather_kernel"]) | 1
    fade0, fade1 = float(pf["bottom_fade_start"]), float(pf["bottom_fade_end"])
    core = np.zeros((size, size), np.uint8)
    lip_top = 1.0
    cx, cy, rx = size * 0.5, size * float(pf["mouth_cy_ratio"]), size * float(pf["mouth_rx_ratio"])
    if lip_hull is not None:
        x, _y, w, _h = cv2.boundingRect(lip_hull)
        ys = lip_hull[:, 0, 1].astype(np.float32)
        lip_top = float(ys.min()) / size
        cx, cy = x + w * 0.5, float((ys.min() + ys.max()) * 0.5) + size * 0.015
        rx = float(np.clip(w * 0.60, size * 0.24, size * max(0.24, float(pf["mouth_rx_ratio"]) + 0.04)))
        cv2.fillConvexPoly(core, lip_hull, 255)
        k = max(3, int(round(size * 0.045)) | 1)
        core = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if pf["mask_preset"] == "natural_jaw":
        rx = size * float(pf["mouth_rx_ratio"])
    ry_down = float(pf["mouth_ry_ratio"])
    ry_up = float(pf["mouth_ry_top_ratio"]) or ry_down
    center = (int(round(cx)), int(round(cy)))
    cv2.ellipse(core, center, (int(round(rx)), int(round(size * ry_down))), 0, 0, 180, 255, -1)
    cv2.ellipse(core, center, (int(round(rx)), int(round(size * ry_up))), 0, 180, 360, 255, -1)
    grown = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blur, blur)))
    alpha = cv2.GaussianBlur(grown.astype(np.float32) / 255.0, (blur, blur), 0)
    alpha[core > 0] = 1.0
    rows = np.arange(size, dtype=np.float32) / float(size)
    alpha *= np.clip((fade1 - rows) / max(1e-3, fade1 - fade0), 0.0, 1.0)[:, None]
    # Chặn trên: không chạm đầu mũi, và chừa đủ chỗ để môi trên vẫn được dán trọn
    top = max(nose_y + 0.03, min(float(pf["y_top_clip"]), lip_top - 0.05))
    alpha *= np.clip((rows - top) / 0.05, 0.0, 1.0)[:, None]
    edge = np.ones(size, np.float32)
    edge[:4] = edge[-4:][::-1] = np.linspace(0.0, 1.0, 4, dtype=np.float32)
    return np.clip(alpha * edge[None, :], 0.0, 1.0)


def masks_from_lips(lips: np.ndarray, coords, old_pads, profile: dict, nose_ys=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Dựng lại alpha từ vùng môi đã lưu trong mouth_masks.npz, nên đổi preset hoặc pads không phải chạy lại BiSeNet.
    Mặt nạ được làm mượt nhẹ theo thời gian (0.85 khung hiện tại + 0.15 khung trước), không đụng tới điểm ảnh răng/môi.
    """
    n, size = lips.shape[0], lips.shape[1]
    out_lips, out = np.zeros_like(lips), np.zeros_like(lips)
    prev = None
    for i in range(n):
        lip = lips[i]
        h = float(coords[i][3]) if i < len(coords) else 200.0
        s = max(0.5, h / 200.0)
        top0, bot0 = round(old_pads[0] * s), round(old_pads[1] * s)
        top1, bot1 = round(profile["pads"][0] * s), round(profile["pads"][1] * s)
        if (top0, bot0) != (top1, bot1):
            k = (h + top0 + bot0) / (h + top1 + bot1)
            m = np.float32([[1, 0, 0], [0, k, size * (top1 - top0) / (h + top1 + bot1)]])
            lip = cv2.warpAffine(lip, m, (size, size), flags=cv2.INTER_LINEAR)
        out_lips[i] = lip
        pts = cv2.findNonZero((lip > 127).astype(np.uint8))
        nose = 0.0
        if nose_ys is not None and i < len(nose_ys) and i < len(coords):
            nose = float(np.clip((nose_ys[i] - coords[i][1] + top1) / (h + top1 + bot1), 0.0, 0.58))
        cur = make_alpha(cv2.convexHull(pts) if pts is not None and len(pts) > 8 else None, size, profile, nose)
        prev = cur if prev is None else 0.85 * cur + 0.15 * prev
        out[i] = np.round(prev * 255.0).astype(np.uint8)
    return out, out_lips


def lip_hull_from_parsing(parsing: np.ndarray, size: int = MASK_SIZE) -> np.ndarray | None:
    lip = np.isin(parsing, _LIP_CLASSES).astype(np.uint8)
    lip[: int(lip.shape[0] * 0.45)] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lip, connectivity=8)
    if n <= 1:
        return None
    biggest = int(stats[1:, cv2.CC_STAT_AREA].max())
    if biggest < 0.004 * lip.size:
        return None
    keep = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.15 * biggest])
    pts = np.argwhere(keep)[:, ::-1].astype(np.float32) * (size / float(lip.shape[0]))
    return cv2.convexHull(np.round(pts).astype(np.int32))


def build_mouth_masks(avatar_dir: str, stride: int = 2) -> dict:
    import torch
    from PIL import Image

    from avatars.musetalk.utils.face_parsing import FaceParsing

    profile = get_profile(os.path.basename(os.path.normpath(avatar_dir)))
    pads = profile["pads"]
    frames_dir = os.path.join(avatar_dir, "frames")
    names = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    coords, _ = load_coords(avatar_dir, "wav2lip")
    n = min(len(names), len(coords))
    if n == 0:
        raise ValueError(f"{avatar_dir}: thiếu frames hoặc coords_wav2lip.json")
    parser = FaceParsing()
    keys = sorted(set(range(0, n, max(1, stride))) | {n - 1})
    hulls: dict[int, np.ndarray | None] = {}
    for i in keys:
        img = cv2.imread(os.path.join(frames_dir, names[i]))
        y1, y2, x1, x2 = wav2lip_box(coords[i], img.shape[0], img.shape[1], pads)
        rgb = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            inp = parser.preprocess(Image.fromarray(rgb).resize((PARSE_SIZE, PARSE_SIZE), Image.BILINEAR))[None]
            if has_cuda():
                inp = inp.cuda()
            seg = parser.net(inp)[0][0].argmax(0).cpu().numpy()
        hulls[i] = lip_hull_from_parsing(seg)
    found = [i for i in keys if hulls[i] is not None]
    masks = np.zeros((n, MASK_SIZE, MASK_SIZE), np.float32)
    lips = np.zeros_like(masks)
    for i in keys:
        hull = hulls[i]
        if hull is None and found:
            hull = hulls[min(found, key=lambda k: abs(k - i))]
        masks[i] = make_alpha(hull, profile=profile)
        if hull is not None:
            cv2.fillConvexPoly(lips[i], hull, 1.0)
    for lo, hi in zip(keys[:-1], keys[1:]):
        for i in range(lo + 1, hi):
            # Lấy phần hợp của 2 khung kề để không bao giờ hở mép môi gốc
            masks[i] = np.maximum(masks[lo], masks[hi])
            lips[i] = np.maximum(lips[lo], lips[hi])
    out = os.path.join(avatar_dir, "mouth_masks.npz")
    tmp = os.path.join(avatar_dir, "mouth_masks_tmp.npz")
    np.savez_compressed(
        tmp,
        masks=np.round(masks * 255.0).astype(np.uint8),
        lips=np.round(lips * 255.0).astype(np.uint8),
        mode=MASK_MODE,
        pads=np.asarray(pads, dtype=np.int32),
    )
    os.replace(tmp, out)
    return {"frames": n, "keyframes": len(keys), "lips_found": len(found), "path": out}
