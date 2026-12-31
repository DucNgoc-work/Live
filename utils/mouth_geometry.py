"""Mặt nạ elip mềm bám đúng vị trí miệng của TỪNG khung hình.

Hộp mặt trong coords.json chỉ cho biết khung chữ nhật của khuôn mặt. Khi nhân vật quay đầu, miệng lệch
khỏi tâm hộp nên elip đặt cố định ở giữa để lọt khóe miệng gốc ra ngoài (nhìn như có hai miệng chồng nhau).
Ở đây dùng BiSeNet để tìm môi và vùng da, dựng elip theo miệng thật rồi làm mềm bằng Gaussian.
Kết quả lưu ở data/avatars/<id>/mouth_geom.npz, chỉ phải tính một lần cho mỗi nhân vật.
"""
import os

import cv2
import numpy as np

from utils.avatar_prep import compute_face_yxyx, coords_sha1
from utils.device import autocast_fp16, get_device, release_vram
from utils.logger import get_logger

logger = get_logger("MouthGeometry")

SIZE = 128
VERSION = 8
_SKIN = 1
_EYES = ((4,), (5,))
_NOSE = 10
_LIPS = (11, 12, 13)
_PARSE_DIR = os.path.join("models", "face-parse-bisent")


def _smoothstep(n: int, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.arange(n, dtype=np.float32) / n - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_masks(lip_box, face: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """lip_box = (cx, cy, w, h) theo tỉ lệ 0..1 của hộp mặt. Trả về uint8:
    (mặt nạ môi + cằm, vùng da lấy màu, mặt nạ sát môi dành cho ảnh dự đoán độ phân giải thấp)."""
    cx, cy, w, h = [float(v) * SIZE for v in lip_box]

    def lip_ellipse(side: float, up: float, down: float, min_ax: float) -> np.ndarray:
        ax = max(min_ax, 0.5 * w + side * SIZE)
        top, bottom = cy - 0.5 * h - up * SIZE, cy + 0.5 * h + down * SIZE
        out = np.zeros((SIZE, SIZE), np.float32)
        center = (int(round(cx)), int(round((top + bottom) / 2)))
        cv2.ellipse(out, center, (int(round(ax)), max(4, int(round((bottom - top) / 2)))), 0, 0, 360, 1.0, -1)
        return out

    mask = lip_ellipse(0.095, 0.065, 0.195, 0.22 * SIZE)
    tight = lip_ellipse(0.085, 0.055, 0.175, 0.22 * SIZE)
    mouth = np.zeros((SIZE, SIZE), np.float32)
    cv2.ellipse(
        mouth, (int(round(cx)), int(round(cy))),
        (int(round(0.5 * w + 0.05 * SIZE)), int(round(0.5 * h + 0.06 * SIZE))), 0, 0, 360, 1.0, -1,
    )
    if face is not None:
        # Không để ảnh dự đoán tràn ra nền/tóc, đồng thời nới nhẹ xuống dưới cằm để khi mở miệng không bị cắt/vỡ cằm
        chin_k = np.zeros((5, 3), dtype=np.uint8)
        chin_k[2:, :] = 1
        face_jaw = cv2.dilate(face.astype(np.uint8), chin_k, iterations=1).astype(np.float32)
        inner = cv2.erode(face_jaw, np.ones((3, 3), np.uint8))
        mask = np.maximum(mask * inner, mouth * face_jaw)
        tight = tight * face_jaw
        skin = face.astype(np.float32) * (1.0 - mouth)
    else:
        skin = 1.0 - mouth

    # Chỉ dùng nửa dưới khuôn mặt và nới đáy lên 91..98.5% để môi dưới mở rộng không bao giờ bị cắt
    side = _smoothstep(SIZE, 0.06, 0.14)
    bot = 1.0 - _smoothstep(SIZE, 0.91, 0.985)
    ramp = (_smoothstep(SIZE, 0.50, 0.58) * bot)[:, None] * (side * side[::-1])[None, :]
    # Làm mờ êm ở viền ngoài và chỉ ép lõi đã thu gọn (erode 5x5) về 1.0 để tránh gờ oval cứng
    mask = cv2.GaussianBlur(mask, (0, 0), 0.022 * SIZE)
    tight = cv2.GaussianBlur(tight, (0, 0), 0.022 * SIZE)
    mouth_core = cv2.erode((mouth > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(np.float32)
    mask = cv2.GaussianBlur(np.maximum(mask, mouth_core), (0, 0), 1.4) * ramp
    tight = cv2.GaussianBlur(np.maximum(tight, mouth_core), (0, 0), 1.4) * ramp
    skin[: int(0.42 * SIZE)] = 0.0
    return tuple(np.clip(m * 255.0, 0, 255).astype(np.uint8) for m in (mask, skin, tight))


def default_geometry() -> tuple[np.ndarray, ...]:
    return build_masks((0.50, 0.75, 0.38, 0.12), None)


def _parse_faces(frames, coords, device: str):
    import torch
    from avatars.musetalk.utils.face_parsing.model import BiSeNet

    net = BiSeNet(os.path.join(_PARSE_DIR, "resnet18-5c106cde.pth"))
    net.load_state_dict(torch.load(os.path.join(_PARSE_DIR, "79999_iter.pth"), map_location="cpu"))
    net = net.to(device).eval()
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    bs = 8 if device == "cuda" else 2
    labels = []
    with torch.inference_mode(), autocast_fp16(device):
        for s in range(0, len(frames), bs):
            crops = []
            for i in range(s, min(len(frames), s + bs)):
                y1, y2, x1, x2 = compute_face_yxyx(coords[i] if i < len(coords) else None, frames[i].shape[:2])
                crops.append(cv2.resize(frames[i][y1:y2, x1:x2], (512, 512), interpolation=cv2.INTER_LINEAR)[..., ::-1])
            x = torch.from_numpy(np.stack(crops)).to(device).permute(0, 3, 1, 2).float() / 255.0
            out = net((x - mean) / std)[0].argmax(1).to(torch.uint8)
            labels.append(out[:, ::4, ::4].cpu().numpy())
    return np.concatenate(labels, axis=0)


def _smooth_track(track: np.ndarray, sigma: float) -> np.ndarray:
    """Nội suy các khung không nhận ra rồi làm mượt theo thời gian để hình ghép không rung."""
    n = len(track)
    idx, r = np.arange(n), int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = np.empty_like(track)
    for c in range(track.shape[1]):
        good = ~np.isnan(track[:, c])
        filled = np.interp(idx, idx[good], track[good, c])
        out[:, c] = np.convolve(np.pad(filled, r, mode="edge"), k / k.sum(), mode="valid")
    return out


def compute_alignment(labels, lip_boxes, frames, coords) -> np.ndarray:
    """Ma trận 2x3 cho từng khung: ảnh gốc -> ô vuông [0,1]x[0,1] với hai mắt nằm ngang, môi ở 74% chiều cao.
    Wav2Lip chỉ học mặt thẳng nên đầu nghiêng phải được xoay thẳng trước, ghép xong mới xoay trả lại."""
    n = len(labels)
    boxes = np.array([compute_face_yxyx(coords[i] if i < len(coords) else None, frames[i].shape[:2]) for i in range(n)], np.float32)
    top, left = boxes[:, 0], boxes[:, 2]
    fh, fw = boxes[:, 1] - top, boxes[:, 3] - left
    pts = np.full((n, 6), np.nan, np.float32)
    for i, lab in enumerate(labels):
        eyes = []
        for cls in _EYES:
            ys, xs = np.nonzero(np.isin(lab[: SIZE * 2 // 3], cls))
            if xs.size > 8:
                eyes.append((left[i] + (xs.mean() + 0.5) / SIZE * fw[i], top[i] + (ys.mean() + 0.5) / SIZE * fh[i]))
        if len(eyes) == 2:
            pts[i, :4] = np.ravel(sorted(eyes))
    pts[:, 4], pts[:, 5] = left + lip_boxes[:, 0] * fw, top + lip_boxes[:, 1] * fh
    if (~np.isnan(pts[:, 0])).sum() < max(2, n // 4):
        # Không thấy mắt (kính râm, che mặt): dùng thẳng hộp mặt
        zero = np.zeros(n, np.float32)
        return np.stack([1 / fw, zero, -left / fw, zero, 1 / fh, -top / fh], 1).reshape(n, 2, 3)
    pts = _smooth_track(pts, 2.0)
    out = np.empty((n, 2, 3), np.float32)
    for i in range(n):
        e0, e1, mouth = pts[i, :2], pts[i, 2:4], pts[i, 4:]
        eye = (e0 + e1) / 2
        u = (e1 - e0) / max(1e-3, float(np.linalg.norm(e1 - e0)))
        v = np.array([-u[1], u[0]], np.float32)
        height = 2.2 * float(np.linalg.norm(mouth - eye))
        width = 0.8 * height
        origin = u * (float(np.dot(eye + mouth, u)) / 2 - width / 2) + v * (float(np.dot(mouth, v)) - 0.74 * height)
        out[i] = [[*(u / width), -np.dot(origin, u) / width], [*(v / height), -np.dot(origin, v) / height]]
    return out


def compute_geometry(frames, coords, device: str | None = None) -> tuple[np.ndarray, ...]:
    device = device or get_device()
    labels = _parse_faces(frames, coords, device)
    n = len(labels)
    boxes = np.full((n, 4), np.nan, np.float32)
    for i, lab in enumerate(labels):
        lips = np.isin(lab, _LIPS)
        lips[: int(0.45 * SIZE)] = False
        ys, xs = np.nonzero(lips)
        if xs.size >= 25:
            x0, x1 = np.percentile(xs, (1, 99))
            y0, y1 = np.percentile(ys, (1, 99))
            boxes[i] = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + 1, y1 - y0 + 1)
    boxes /= SIZE
    good = ~np.isnan(boxes[:, 0])
    if good.sum() < max(1, n // 4):
        raise RuntimeError(f"chỉ tìm thấy môi ở {int(good.sum())}/{n} khung")
    boxes = _smooth_track(boxes, 1.5)

    out = np.empty((3, n, SIZE, SIZE), np.uint8)
    for i, lab in enumerate(labels):
        face = np.isin(lab, (_SKIN, _NOSE) + _LIPS).astype(np.uint8)
        face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        out[:, i] = build_masks(boxes[i], face)
    # Tỉ lệ vùng trong miệng (răng, lưỡi) so với môi: dưới 8% coi là miệng khép
    inner = (labels == 11).sum(axis=(1, 2)) / np.maximum(1, np.isin(labels, _LIPS).sum(axis=(1, 2)))
    return out[0], out[1], out[2], inner.astype(np.float32), compute_alignment(labels, boxes, frames, coords)


def load_or_compute(avatar_dir: str, frames, coords) -> tuple[np.ndarray, ...] | None:
    path = os.path.join(avatar_dir, "mouth_geom.npz")
    sha = coords_sha1(coords)
    if os.path.isfile(path):
        try:
            with np.load(path, allow_pickle=False) as z:
                if int(z["version"]) == VERSION and str(z["sha"]) == sha and len(z["masks"]) == len(frames):
                    return z["masks"], z["skins"], z["tights"], z["openness"], z["align"]
        except Exception as exc:
            logger.warning(f"Không đọc được {path}: {exc}")
    if not coords or not os.path.isfile(os.path.join(_PARSE_DIR, "79999_iter.pth")):
        return None
    try:
        geom = compute_geometry(frames, coords)
    except Exception as exc:
        logger.warning(f"Không dựng được mặt nạ theo miệng ({exc}) -> dùng elip mềm mặc định.")
        return None
    finally:
        release_vram()
    try:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **dict(zip(("masks", "skins", "tights", "openness", "align"), geom)), sha=np.asarray(sha), version=np.asarray(VERSION))
        os.replace(tmp, path)
        logger.info(f"Đã lưu mặt nạ miệng cho {len(geom[0])} khung -> {path}")
    except OSError as exc:
        logger.warning(f"Không ghi được {path}: {exc}")
    return geom
