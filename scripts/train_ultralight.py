"""
Huấn luyện checkpoint Ultralight (UNet 160x160 + HuBERT) cho từng nhân vật trên GPU NVIDIA (CUDA).

Mặc định lưu tại:
  data/avatars/<avatar_id>/ultralight.pth  (UltralightAvatar tự động nạp file này)

Ví dụ chạy trên máy có GPU NVIDIA:
  # Train 1 nhân vật (khuyến nghị 80-150 epoch, ~1-2 phút trên RTX 3060/4060):
  python scripts/train_ultralight.py --avatar_id tam --epochs 100 --batch_size 16

  # Train toàn bộ 7 nhân vật sẵn có:
  python scripts/train_ultralight.py --all --epochs 100 --batch_size 16
"""
import argparse
import glob
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avatars.ultralight.audio2feature import Audio2Feature
from avatars.ultralight.unet import Model as UltralightUNet
from utils.audio import decode_bytes_to_pcm16, extract_ref_wav_from_video


def _load_avatar_crops(avatar_dir: Path) -> tuple[list[np.ndarray], str]:
    frames_dir = avatar_dir / "frames"
    img_paths = sorted(
        list(frames_dir.glob("*.jpg"))
        + list(frames_dir.glob("*.jpeg"))
        + list(frames_dir.glob("*.png"))
    )
    if not img_paths:
        raise FileNotFoundError(f"Không tìm thấy khung hình trong {frames_dir}")

    # Ưu tiên coords.pkl (vuông 1:1 theo landmark chuẩn Ultralight -> miệng chiếm tối đa độ phân giải 160x160)
    coords_pkl_path = avatar_dir / "coords.pkl"
    landmark_coords = []
    if coords_pkl_path.is_file():
        with open(coords_pkl_path, "rb") as f:
            landmark_coords = pickle.load(f) or []

    coords = []
    coords_path = avatar_dir / "coords.json"
    if coords_path.is_file():
        with open(coords_path, "r", encoding="utf-8") as f:
            coords = json.load(f) or []

    use_landmark = len(landmark_coords) >= len(img_paths)
    coord_mode = "landmark" if use_landmark else "full_face"

    crops = []
    for idx, p in enumerate(img_paths):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        H, W = frame.shape[:2]
        if use_landmark and idx < len(landmark_coords) and len(landmark_coords[idx]) == 4:
            x1, y1, x2, y2 = [int(v) for v in landmark_coords[idx]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
        elif idx < len(coords) and coords[idx] and len(coords[idx]) == 4:
            a, b, c, d = [int(v) for v in coords[idx]]
            x1, y1, x2, y2 = a, b, a + c, b + d
            if x2 > W + 4 or y2 > H + 4 or c <= 20 or d <= 20:
                y1, y2, x1, x2 = a, b, c, d
            pad_b = int((y2 - y1) * 0.08)
            y1 = max(0, y1)
            y2 = min(H, y2 + pad_b)
            x1 = max(0, x1)
            x2 = min(W, x2)
        else:
            y1, y2, x1, x2 = int(H * 0.15), int(H * 0.78), int(W * 0.25), int(W * 0.75)
        crop_168 = cv2.resize(frame[y1:y2, x1:x2], (168, 168), interpolation=cv2.INTER_AREA)
        crops.append(crop_168[4:164, 4:164].copy())  # 160x160 BGR khớp 100% UltralightAvatar
    return crops, coord_mode


def _extract_hubert_features(avatar_dir: Path, hubert: Audio2Feature) -> np.ndarray:
    ref_wav = avatar_dir / "ref.wav"
    if not ref_wav.is_file():
        src_mp4 = avatar_dir / "source.mp4"
        if not src_mp4.is_file():
            raise FileNotFoundError(f"Thiếu cả ref.wav lẫn source.mp4 trong {avatar_dir}")
        extract_ref_wav_from_video(str(src_mp4), str(ref_wav))

    pcm16 = decode_bytes_to_pcm16(ref_wav.read_bytes(), target_rate=16000)
    speech = pcm16.astype(np.float32) / 32768.0
    feat = hubert.get_hubert_from_16k_speech(speech)
    if isinstance(feat, torch.Tensor):
        feat = feat.detach().cpu().numpy()
    feat = np.asarray(feat, dtype=np.float32)
    if feat.ndim == 3:
        feat = feat[0]
    return feat  # [T_50hz, 1024]


class UltralightAvatarDataset(Dataset):
    """Dataset cặp (ảnh tham chiếu + ảnh che mặt) & cửa sổ HuBERT (16, 32, 32) khớp 100% UltralightAvatar."""

    def __init__(self, crops_160: list[np.ndarray], hubert_50hz: np.ndarray, fps: int = 25):
        self.crops = crops_160
        self.hubert = hubert_50hz
        self.fps = fps
        self.n = len(crops_160)

    def __len__(self):
        return self.n

    def _get_audio_win(self, frame_idx: int) -> np.ndarray:
        center = int(frame_idx * 50.0 / float(self.fps))
        start = center - 8
        end = start + 16
        T = self.hubert.shape[0]
        out = np.zeros((16, 1024), dtype=np.float32)
        s_src = max(0, start)
        e_src = min(T, end)
        if e_src > s_src:
            out[s_src - start : e_src - start] = self.hubert[s_src:e_src]
        return out.reshape(16, 32, 32)

    def __getitem__(self, idx: int):
        target = self.crops[idx]
        # Chọn ảnh tham chiếu khác khung hiện tại để mạng học khẩu hình thật từ HuBERT
        ref_idx = idx
        if self.n > 1:
            ref_idx = random.randint(0, self.n - 1)
            if ref_idx == idx:
                ref_idx = (idx + 1) % self.n
        ref_face = self.crops[ref_idx]

        masked = target.copy()
        cv2.rectangle(masked, (5, 5), (154, 149), (0, 0, 0), -1)

        img_in = np.concatenate((ref_face, masked), axis=2).astype(np.float32) / 255.0
        img_in = np.transpose(img_in, (2, 0, 1))
        img_gt = np.transpose(target.astype(np.float32) / 255.0, (2, 0, 1))
        aud = self._get_audio_win(idx)

        return (
            torch.from_numpy(img_in),
            torch.from_numpy(aud),
            torch.from_numpy(img_gt),
        )


def train_one_avatar(
    avatar_id: str,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 1e-3,
    device_str: str = "auto",
    hubert: Audio2Feature | None = None,
    resume: bool = False,
) -> Path:
    avatar_dir = PROJECT_ROOT / "data" / "avatars" / avatar_id
    if not avatar_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nhân vật: {avatar_dir}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    print(f"\n=== Huấn luyện Ultralight cho '{avatar_id}' trên {str(device).upper()} ===")
    t_start = time.perf_counter()

    crops, coord_mode = _load_avatar_crops(avatar_dir)
    if hubert is None:
        hubert = Audio2Feature(model_path=str(PROJECT_ROOT / "models" / "hubert-large-ls960-ft"))
    hubert_feat = _extract_hubert_features(avatar_dir, hubert)
    print(f"  Khung hình: {len(crops)} (160x160, coord_mode={coord_mode}) | HuBERT: {hubert_feat.shape}")

    ds = UltralightAvatarDataset(crops, hubert_feat, fps=25)
    dl = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, drop_last=False, num_workers=0)

    model = UltralightUNet(6, mode="hubert").to(device)
    out_path = avatar_dir / "ultralight.pth"
    if resume and out_path.is_file():
        ckpt = torch.load(str(out_path), map_location=device, weights_only=False)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(sd, strict=False)
        print(f"  Tiếp tục huấn luyện từ {out_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    l1 = nn.L1Loss(reduction="none")

    # Trọng số cao hơn ở vùng môi/răng + gradient loss giữ nét cạnh môi không bị bệt L1
    weight_map = torch.ones((1, 1, 160, 160), device=device)
    if coord_mode == "landmark":
        weight_map[:, :, 35:130, 20:140] = 3.0
    else:
        weight_map[:, :, 80:155, 25:135] = 3.0

    def _sharp_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        base = (l1(pred, gt) * weight_map).mean()
        gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        gx_g = gt[:, :, :, 1:] - gt[:, :, :, :-1]
        gy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        gy_g = gt[:, :, 1:, :] - gt[:, :, :-1, :]
        grad = 0.25 * (l1(gx_p, gx_g).mean() + l1(gy_p, gy_g).mean())
        return base + grad

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for img_in, aud, img_gt in dl:
            img_in = img_in.to(device, non_blocking=use_amp)
            aud = aud.to(device, non_blocking=use_amp)
            img_gt = img_gt.to(device, non_blocking=use_amp)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    pred = model(img_in, aud)
                    loss = _sharp_loss(pred, img_gt)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(img_in, aud)
                loss = _sharp_loss(pred, img_gt)
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  Epoch {epoch:3d}/{epochs} | loss={avg_loss:.5f} | best={best_loss:.5f} | {elapsed:.1f}s")

    torch.save(
        {
            "state_dict": best_state or model.state_dict(),
            "avatar_id": avatar_id,
            "epochs": epochs,
            "best_loss": best_loss,
            "mode": "hubert",
            "coord_mode": coord_mode,
        },
        str(out_path),
    )
    print(f"  Đã lưu checkpoint -> {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện checkpoint Ultralight (HuBERT) cho nhân vật")
    parser.add_argument("--avatar_id", type=str, default="tam", help="ID nhân vật (VD: tam, phuongloan, chinh)")
    parser.add_argument("--all", action="store_true", help="Train tất cả nhân vật trong data/avatars/")
    parser.add_argument("--epochs", type=int, default=100, help="Số epoch (GPU khuyến nghị 80-150)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (GPU 8GB+: 16-32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--resume", action="store_true", help="Train tiếp từ ultralight.pth cũ")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    hubert = Audio2Feature(model_path=str(PROJECT_ROOT / "models" / "hubert-large-ls960-ft"))

    if args.all:
        avatars_root = PROJECT_ROOT / "data" / "avatars"
        ids = sorted(
            d.name for d in avatars_root.iterdir()
            if d.is_dir() and (d / "frames").is_dir()
        )
    else:
        ids = [args.avatar_id]

    for av_id in ids:
        train_one_avatar(
            avatar_id=av_id,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_str=args.device,
            hubert=hubert,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
