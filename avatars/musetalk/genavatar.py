"""Chuẩn bị dữ liệu MuseTalk cho một nhân vật, dùng lại frames/ sẵn có.

  1. coords_musetalk.json         : tọa độ, dựng được trên CPU
  2. musetalk/latents.pt, mask/   : latent VAE và mặt nạ, chỉ dựng khi có CUDA và đủ trọng số (--latents)

Không ghi đè frames/, full_imgs/ hay tọa độ của Wav2Lip/Ultralight. Thiếu bước 2 thì MuseTalk vẫn chạy,
chỉ chậm hơn ở vòng lặp nền đầu tiên vì phải tính dần.

  python -m avatars.musetalk.genavatar --avatar_id minhthu
  python -m avatars.musetalk.genavatar --avatar_id minhthu --latents
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2

from avatars.coords import save_coords
from avatars.face_landmarks import build_coords


def _frame_paths(avatar_dir: Path) -> list[str]:
    folder = avatar_dir / "frames"
    return sorted(str(p) for ext in ("*.jpg", "*.png") for p in folder.glob(ext)) if folder.is_dir() else []


def _coords_count(path: Path) -> int:
    try:
        return len(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return -1


def _extract_frames(video: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imwrite(str(out_dir / f"{i:05d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            i += 1
    finally:
        cap.release()
    if i == 0:
        raise ValueError(f"Không đọc được khung hình từ {video}")


def generate_avatar(video_path: str = "", avatar_id: str = "", save_path: str = "data/avatars", progress_callback=None) -> dict:
    avatar_dir = (Path(save_path) / avatar_id).resolve()
    paths = _frame_paths(avatar_dir)
    if not paths:
        video = Path(video_path).resolve() if video_path else avatar_dir / "source.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"Không có frames/ và không tìm thấy video {video}")
        _extract_frames(video, avatar_dir / "frames")
        paths = _frame_paths(avatar_dir)
    if progress_callback:
        progress_callback(20)
    out = str(avatar_dir / "coords_musetalk.json")
    if not Path("models/scrfd_2.5g_kps.onnx").is_file() and _coords_count(Path(out)) == len(paths):
        # Máy không có bộ dò mặt để dựng lại, nhưng tọa độ sẵn có đã khớp số khung thì dùng tiếp
        print(f"Thiếu models/scrfd_2.5g_kps.onnx, dùng lại {out} ({len(paths)} khung)")
    else:
        out = save_coords(str(avatar_dir), "musetalk", build_coords(paths, ("musetalk",))["musetalk"])
    if progress_callback:
        progress_callback(100)
    return {"avatar_id": avatar_id, "model": "musetalk", "frames": len(paths), "coords_path": out}


def save_prepared(av, n: int | None = None) -> dict:
    """Tính latent + mặt nạ bằng chính các hàm của MuseTalkAvatar rồi ghi vào data/avatars/<id>/musetalk/."""
    import torch

    n = len(av.frames) if n is None else n
    final = Path(av.avatar_dir).resolve() / "musetalk"
    tmp = final.with_name("musetalk_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "mask").mkdir(parents=True)
    latents, masks = [], 0
    try:
        with torch.no_grad():
            for i in range(n):
                frame = av.frames[i]
                box = av._get_musetalk_box(i, frame.shape[:2])
                y1, y2, x1, x2 = box
                latents.append(av._get_cached_latent(i, frame, box).float().cpu())
                m = av._get_face_parsing_mask(i, frame[y1:y2, x1:x2])
                if m is not None:
                    cv2.imwrite(str(tmp / "mask" / f"{i:05d}.png"), (m * 255.0).round().astype("uint8"))
                    masks += 1
                av._latent_cache.pop(i, None)
                av._parsing_mask_cache.pop(i, None)
        torch.save(torch.cat(latents, dim=0), str(tmp / "latents.pt"))
        meta = {"signature": av.prepared_signature(), "frames": n, "masks": masks, "extra_margin": av.extra_margin}
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        return meta
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def generate_latents(avatar_id: str) -> dict:
    from utils.device import has_cuda

    if not has_cuda():
        raise RuntimeError("Dựng latents MuseTalk cần GPU CUDA.")
    from avatars.musetalk_avatar import MuseTalkAvatar

    av = MuseTalkAvatar(avatar_id=avatar_id)
    if av.vae is None:
        raise RuntimeError("Chưa đủ trọng số MuseTalk (unet.pth / VAE / Whisper).")
    av._latent_cache.clear()
    av._mask_dir = ""
    return save_prepared(av)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dựng coords_musetalk.json cho nhân vật")
    ap.add_argument("--avatar_id", required=True)
    ap.add_argument("--video_path", default="", help="Chỉ dùng khi nhân vật chưa có frames/")
    ap.add_argument("--latents", action="store_true", help="Dựng thêm musetalk/latents.pt và mask/ (cần CUDA)")
    a = ap.parse_args()
    print(generate_avatar(a.video_path, a.avatar_id))
    if a.latents:
        print(generate_latents(a.avatar_id))
