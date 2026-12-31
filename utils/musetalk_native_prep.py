"""Chuẩn bị dữ liệu căn chỉnh GỐC cho MuseTalk (không đụng coords.pkl / coords.json của Wav2Lip/Ultralight):
- Dùng BiSeNet (models/face-parse-bisent) trên GPU để xác định sống mũi (landmark[29] tương đương),
  giữ trọn trán phía trên lông mày, đáy dừng gọn sát dưới cằm (extra_margin=10, không lấn xuống cổ áo).
- Xuất:
  * data/avatars/<id>/coords_mt.pkl      (list (x1, y1, x2, y2))
  * data/avatars/<id>/mask/%05d.png      (mặt nạ từ blending.get_image_prepare_material, expand=1.5)
  * data/avatars/<id>/mask_coords.pkl    (list crop_box)
  * data/avatars/<id>/latents_mt.pt      (encode bằng VAE float32 -> lưu tensor fp16 [N, 8, 32, 32])

Chạy:
  venv\\Scripts\\python.exe utils\\musetalk_native_prep.py chinh phuongloan
"""
import glob
import hashlib
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from avatars.musetalk.models.vae import VAE
from avatars.musetalk.utils.blending import get_image_prepare_material
from avatars.musetalk.utils.face_parsing import FaceParsing
from utils.avatar_prep import compute_face_yxyx
from utils.device import get_device, release_vram
from utils.logger import get_logger

logger = get_logger("MuseTalkNativePrep")

NATIVE_VERSION = 1


def coords_mt_sha1(coords: list[tuple[int, int, int, int]]) -> str:
    payload = json.dumps([list(c) for c in coords], separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def _smooth_1d(arr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(arr.astype(np.float32), r, mode="edge"), k, mode="valid")


def _detect_native_boxes(frames: list[np.ndarray], old_coords: list, fp: FaceParsing, extra_margin: int = 10):
    """Đặt đường y=0.50 đúng giữa sống mũi (landmark[29]), giữ nguyên trán phía trên lông mày,
    dừng gọn dưới cằm (chin_y + extra_margin, không lấn xuống cổ áo)."""
    n = len(frames)
    raw = np.zeros((n, 4), dtype=np.float32)  # (x1, y1, x2, y2)
    valid = np.zeros(n, dtype=bool)
    H, W = frames[0].shape[:2]

    for i, frame in enumerate(frames):
        cy1, cy2, cx1, cx2 = compute_face_yxyx(old_coords[i] if i < len(old_coords) else None, (H, W))
        fh, fw = max(1, cy2 - cy1), max(1, cx2 - cx1)
        # Mở rộng cửa sổ quét lên trên 40% để BiSeNet thấy trọn trán + lông mày
        sy1 = max(0, cy1 - int(fh * 0.40))
        sy2 = min(H, cy2 + int(fh * 0.14))
        sx1 = max(0, cx1 - int(fw * 0.18))
        sx2 = min(W, cx2 + int(fw * 0.18))
        crop = frame[sy1:sy2, sx1:sx2]
        if crop.size == 0:
            continue

        # Lấy label map gốc (chưa gộp lớp) từ BiSeNet
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((512, 512), Image.BILINEAR)
        inp = fp.preprocess(pil).unsqueeze(0)
        if torch.cuda.is_available():
            inp = inp.cuda()
        with torch.no_grad():
            seg = fp.net(inp)[0].squeeze(0).argmax(0).cpu().numpy()

        sh, sw = crop.shape[:2]
        ys_skin, xs_skin = np.nonzero(np.isin(seg, [1, 11, 12, 13]))
        ys_nose, _ = np.nonzero(seg == 10)
        ys_eyes, _ = np.nonzero(np.isin(seg, [4, 5]))
        if ys_skin.size < 50:
            continue

        chin_y = sy1 + float(np.percentile(ys_skin, 99.6)) / 512.0 * sh
        fx1 = sx1 + float(np.percentile(xs_skin, 0.8)) / 512.0 * sw
        fx2 = sx1 + float(np.percentile(xs_skin, 99.2)) / 512.0 * sw

        # Điểm landmark[29]: nằm trên sống mũi (khoảng 55% từ đỉnh mũi xuống đáy mũi)
        if ys_nose.size >= 15:
            ntop = sy1 + float(np.percentile(ys_nose, 4)) / 512.0 * sh
            nbot = sy1 + float(np.percentile(ys_nose, 96)) / 512.0 * sh
            if ys_eyes.size >= 10:
                ebot = sy1 + float(np.percentile(ys_eyes, 95)) / 512.0 * sh
                # Đảm bảo y_half nằm giữa đáy mắt và đáy mũi (đúng sống mũi landmark[29])
                y_half = 0.50 * max(ntop, ebot - 0.12 * (nbot - ntop)) + 0.50 * nbot
            else:
                y_half = 0.52 * ntop + 0.48 * nbot
            # Tinh chỉnh lên nhẹ 10% chiều cao mũi để đúng điểm 29 (trên chóp mũi, dưới 2 mắt)
            y_half -= 0.12 * max(1.0, nbot - ntop)
        else:
            y_half = 0.50 * (cy1 + cy2)

        y2 = min(float(H - 1), chin_y + float(extra_margin))
        half_dist = max(40.0, y2 - y_half)
        y1 = max(0.0, y_half - half_dist)
        # Giữ tỉ lệ ngang tự nhiên của khuôn mặt (không kéo rộng quá cổ áo)
        pad_x = 0.04 * (fx2 - fx1)
        x1 = max(0.0, fx1 - pad_x)
        x2 = min(float(W - 1), fx2 + pad_x)
        if x2 - x1 > 40 and y2 - y1 > 60:
            raw[i] = (x1, y1, x2, y2)
            valid[i] = True

    if not valid.any():
        raise RuntimeError("Không phát hiện được khuôn mặt qua BiSeNet để tạo coords_mt.pkl!")
    idx = np.arange(n)
    out = []
    sm = np.zeros((n, 4), dtype=np.float32)
    for c_i in range(4):
        filled = np.interp(idx, idx[valid], raw[valid, c_i])
        sm[:, c_i] = _smooth_1d(filled, sigma=2.0)
    for i in range(n):
        x1 = int(np.clip(round(sm[i, 0]), 0, W - 2))
        y1 = int(np.clip(round(sm[i, 1]), 0, H - 2))
        x2 = int(np.clip(round(sm[i, 2]), x1 + 24, W))
        y2 = int(np.clip(round(sm[i, 3]), y1 + 32, H))
        out.append((x1, y1, x2, y2))
    return out


def prepare_native_musetalk(avatar_id: str, extra_margin: int = 10, parsing_mode: str = "mouth_chin") -> dict:
    dp = os.path.join("data", "avatars", avatar_id)
    frames_dir = os.path.join(dp, "frames")
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    if not paths:
        raise FileNotFoundError(f"Không có khung hình trong {frames_dir}")
    frames = [cv2.imread(p) for p in paths]
    old_coords = json.load(open(os.path.join(dp, "coords.json"), "r", encoding="utf-8")) if os.path.isfile(os.path.join(dp, "coords.json")) else []

    device = get_device()
    logger.info(f"[{avatar_id}] Bắt đầu chuẩn bị native MuseTalk ({len(frames)} khung, extra_margin={extra_margin}, mode={parsing_mode})...")
    fp = FaceParsing()
    coords_mt = _detect_native_boxes(frames, old_coords, fp, extra_margin=extra_margin)

    # 1. Lưu coords_mt.pkl (KHÔNG ghi đè coords.pkl hay coords.json)
    coords_mt_path = os.path.join(dp, "coords_mt.pkl")
    with open(coords_mt_path, "wb") as f:
        pickle.dump(coords_mt, f)

    # 2. Tạo mask/ và mask_coords.pkl bằng blending.get_image_prepare_material gốc (expand=1.5, upper_boundary_ratio=0.5)
    mask_dir = os.path.join(dp, "mask")
    os.makedirs(mask_dir, exist_ok=True)
    # Xóa mask cũ nếu khác số lượng
    for old_m in glob.glob(os.path.join(mask_dir, "*.png")):
        os.remove(old_m)
    mask_coords = []
    for i, (frame, box) in enumerate(zip(frames, coords_mt)):
        mask_arr, crop_box = get_image_prepare_material(
            frame, box, upper_boundary_ratio=0.5, expand=1.5, fp=fp, mode=parsing_mode
        )
        cv2.imwrite(os.path.join(mask_dir, f"{i:05d}.png"), mask_arr)
        mask_coords.append(crop_box)
    mask_coords_path = os.path.join(dp, "mask_coords.pkl")
    with open(mask_coords_path, "wb") as f:
        pickle.dump(mask_coords, f)

    del fp
    release_vram()

    # 3. Encode latents_mt.pt bằng VAE FLOAT32 (giữ chi tiết màu/môi tốt nhất lúc encode)
    vae = VAE(model_path=os.path.join("models", "sd-vae-ft-mse"), use_float16=False)
    vae.vae = vae.vae.float().to(device).eval()
    lat_list = []
    with torch.inference_mode():
        for frame, (x1, y1, x2, y2) in zip(frames, coords_mt):
            crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            lat = vae.get_latents_for_unet(crop)
            lat_list.append(lat.cpu().to(torch.float16))
    latents = torch.cat(lat_list, dim=0)
    lat_path = os.path.join(dp, "latents_mt.pt")
    torch.save(
        {
            "latents": latents,
            "num_frames": len(frames),
            "img_size": 256,
            "dtype": "float16",
            "coords_mt_sha1": coords_mt_sha1(coords_mt),
            "native_version": NATIVE_VERSION,
            "extra_margin": extra_margin,
            "parsing_mode": parsing_mode,
        },
        lat_path + ".tmp",
    )
    os.replace(lat_path + ".tmp", lat_path)
    del vae, lat_list, latents
    release_vram()

    b0 = coords_mt[0]
    info = {
        "avatar_id": avatar_id,
        "frames": len(frames),
        "box0": b0,
        "y_half0": (b0[1] + b0[3]) // 2,
        "coords_mt_path": coords_mt_path,
        "mask_coords_path": mask_coords_path,
        "latents_mt_path": lat_path,
    }
    logger.info(f"[{avatar_id}] Hoàn tất native MuseTalk: box0={b0}, y_0.50={info['y_half0']} -> {lat_path}")
    return info


if __name__ == "__main__":
    targets = sys.argv[1:] or ["chinh", "phuongloan"]
    for aid in targets:
        print(prepare_native_musetalk(aid))
