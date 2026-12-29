"""
Huấn luyện Ultralight (UNet 160x160 + HuBERT 50Hz) khớp tuyệt đối kiến trúc avatars/ultralight/unet.py.
Khuyến nghị chạy trên Google Colab / Kaggle GPU (T4 / L4 / A100) với AMP fp16.

Checkpoint lưu ra là pure `state_dict` (tương thích `load_state_dict(strict=True)` trên local cổng 8030).

Ví dụ:
  python training/ultralight/train_ultralight.py \
      --dataset_dir training/ultralight/datasets/minhthu \
      --avatar_id minhthu \
      --out_path data/avatars/minhthu/ultralight.pth \
      --epochs 150 --batch_size 16 --lr 1e-3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avatars.ultralight.unet import Model as UltralightUNet


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class UltralightPairDataset(Dataset):
    """Dataset khớp 100% đầu vào [6, 160, 160] BGR [0,1] và HuBERT [16, 32, 32] của UltralightAvatar."""

    def __init__(self, crops_160: list[np.ndarray], hubert_50hz: np.ndarray, indices: list[int], fps: int = 25, is_train: bool = True):
        self.crops = crops_160
        self.hubert = hubert_50hz
        self.indices = list(indices)
        self.fps = float(fps)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.indices)

    def _slice_hubert(self, frame_idx: int) -> np.ndarray:
        center = int(round((frame_idx + 0.5) * 50.0 / self.fps))
        left = center - 8
        right = left + 16
        t_total = int(self.hubert.shape[0])
        out = np.zeros((16, 1024), dtype=np.float32)
        sl = max(0, left)
        sr = min(t_total, right)
        if sr > sl:
            out[sl - left : sr - left] = self.hubert[sl:sr]
        return out.reshape(16, 32, 32)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        target = self.crops[idx]

        # Chọn ref frame khác khung hiện tại TRONG cùng tập split để tránh rò rỉ dữ liệu
        if len(self.indices) > 1:
            if self.is_train:
                ref_idx = random.choice(self.indices)
                if ref_idx == idx:
                    ref_idx = self.indices[(i + 1) % len(self.indices)]
            else:
                ref_idx = self.indices[(i + 1) % len(self.indices)]
        else:
            ref_idx = idx
        ref = self.crops[ref_idx]

        if self.is_train and random.random() < 0.5:
            target = cv2.flip(target, 1)
            ref = cv2.flip(ref, 1)

        masked = target.copy()
        cv2.rectangle(masked, (5, 5), (154, 149), (0, 0, 0), -1)

        img_in = np.concatenate((ref, masked), axis=2).astype(np.float32) / 255.0
        img_in = np.transpose(img_in, (2, 0, 1))
        img_gt = np.transpose(target.astype(np.float32) / 255.0, (2, 0, 1))
        aud = self._slice_hubert(idx)
        return (
            torch.from_numpy(img_in),
            torch.from_numpy(aud),
            torch.from_numpy(img_gt),
        )


def _charbonnier(pred: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    diff = torch.sqrt((pred - target) ** 2 + eps)
    return (diff * weight_map).mean()


def _grad_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gx_g = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gy_g = target[:, :, 1:, :] - target[:, :, :-1, :]
    return 0.5 * (torch.abs(gx_p - gx_g).mean() + torch.abs(gy_p - gy_g).mean())


def _try_build_vgg_perceptual(device: torch.device):
    try:
        from torchvision.models import VGG16_Weights, vgg16

        vgg = vgg16(weights=VGG16_Weights.DEFAULT).features[:16].to(device).eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def _loss(pred_bgr: torch.Tensor, gt_bgr: torch.Tensor) -> torch.Tensor:
            pred_rgb = pred_bgr[:, [2, 1, 0], :, :]
            gt_rgb = gt_bgr[:, [2, 1, 0], :, :]
            f_p = vgg((pred_rgb - mean) / std)
            f_g = vgg((gt_rgb - mean) / std)
            return torch.abs(f_p - f_g).mean()

        return _loss
    except Exception as exc:
        print(f"[Perceptual] Không bật được VGG16 perceptual loss ({exc}) -> bỏ qua.")
        return None


def _save_preview_grid(model: nn.Module, val_ds: UltralightPairDataset, device: torch.device, out_file: Path, count: int = 4) -> None:
    model.eval()
    rows = []
    n = min(count, len(val_ds))
    with torch.no_grad():
        for i in range(n):
            img_in, aud, img_gt = val_ds[i]
            pred = model(img_in.unsqueeze(0).to(device), aud.unsqueeze(0).to(device))[0].cpu().numpy()
            inp_np = img_in.numpy()
            ref_u8 = np.clip(np.transpose(inp_np[:3], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            mask_u8 = np.clip(np.transpose(inp_np[3:], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            pred_u8 = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            gt_u8 = np.clip(np.transpose(img_gt.numpy(), (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            rows.append(np.hstack([ref_u8, mask_u8, pred_u8, gt_u8]))
    if rows:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), np.vstack(rows))


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Ultralight UNet (6ch BGR 160x160 + HuBERT)")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--avatar_id", type=str, default="minhthu")
    parser.add_argument("--out_path", type=str, default="")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--lip_weight", type=float, default=3.0)
    parser.add_argument("--grad_weight", type=float, default=0.25)
    parser.add_argument("--perceptual_weight", type=float, default=0.0)
    parser.add_argument("--preview_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    _seed_everything(args.seed)
    ds_dir = Path(args.dataset_dir).resolve()
    crops_dir = ds_dir / "crops_160"
    hubert_path = ds_dir / "hubert_50hz.npy"
    meta_path = ds_dir / "meta.json"
    if not crops_dir.is_dir() or not hubert_path.is_file():
        raise FileNotFoundError(f"Thiếu crops_160/ hoặc hubert_50hz.npy tại {ds_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    fps = int(meta.get("fps") or 25)
    img_paths = sorted(crops_dir.glob("*.jpg"))
    crops = [cv2.imread(str(p)) for p in img_paths]
    crops = [c for c in crops if c is not None and c.shape[:2] == (160, 160)]
    hubert = np.load(str(hubert_path)).astype(np.float32)
    if len(crops) < 10:
        raise ValueError(f"Quá ít ảnh huấn luyện ({len(crops)}).")

    all_idx = list(range(len(crops)))
    random.shuffle(all_idx)
    val_n = max(1, int(round(len(all_idx) * max(0.05, min(0.3, args.val_ratio)))))
    val_idx = sorted(all_idx[:val_n])
    train_idx = sorted(all_idx[val_n:])

    train_ds = UltralightPairDataset(crops, hubert, train_idx, fps=fps, is_train=True)
    val_ds = UltralightPairDataset(crops, hubert, val_idx, fps=fps, is_train=False)
    train_dl = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True, drop_last=False, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False, drop_last=False, num_workers=0)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_amp = (device.type == "cuda")
    model = UltralightUNet(6, mode="hubert").to(device)

    out_path = Path(args.out_path).resolve() if args.out_path else (PROJECT_ROOT / "data" / "avatars" / args.avatar_id / "ultralight.pth")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and out_path.is_file():
        ck = torch.load(str(out_path), map_location=device, weights_only=False)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
        print(f"[Resume] Đã nạp {out_path}")

    # Weight map: ưu tiên cao quanh vùng môi/răng [35:130, 20:140]
    weight_map = torch.ones((1, 1, 160, 160), device=device)
    weight_map[:, :, 35:130, 20:140] = float(args.lip_weight)
    percep_fn = _try_build_vgg_perceptual(device) if float(args.perceptual_weight) > 0.0 else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    print(
        f"=== Train Ultralight '{args.avatar_id}' | device={str(device).upper()} | AMP={use_amp} | "
        f"train={len(train_ds)} val={len(val_ds)} | epochs={args.epochs} | bs={args.batch_size} ==="
    )
    best_val = math.inf
    best_state = None
    t0 = time.perf_counter()
    preview_dir = ds_dir / "previews"

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for img_in, aud, img_gt in train_dl:
            img_in = img_in.to(device, non_blocking=use_amp)
            aud = aud.to(device, non_blocking=use_amp)
            img_gt = img_gt.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(img_in, aud)
                loss = _charbonnier(pred, img_gt, weight_map) + float(args.grad_weight) * _grad_l1(pred, img_gt)
                if percep_fn is not None:
                    loss = loss + float(args.perceptual_weight) * percep_fn(pred, img_gt)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_dl))
        scheduler.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for img_in, aud, img_gt in val_dl:
                img_in = img_in.to(device, non_blocking=use_amp)
                aud = aud.to(device, non_blocking=use_amp)
                img_gt = img_gt.to(device, non_blocking=use_amp)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(img_in, aud)
                    v_l = _charbonnier(pred, img_gt, weight_map) + float(args.grad_weight) * _grad_l1(pred, img_gt)
                va_loss += float(v_l.item())
        va_loss /= max(1, len(val_dl))

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # Lưu pure state_dict tương thích strict=True
            torch.save(best_state, str(out_path))

        if epoch == 1 or epoch == args.epochs or epoch % max(1, args.epochs // 10) == 0:
            print(f"Epoch {epoch:3d}/{args.epochs} | train={tr_loss:.5f} | val={va_loss:.5f} | best_val={best_val:.5f} | {time.perf_counter()-t0:.1f}s")
        if args.preview_every > 0 and (epoch == 1 or epoch == args.epochs or epoch % args.preview_every == 0):
            _save_preview_grid(model, val_ds, device, preview_dir / f"epoch_{epoch:04d}.jpg")

    if best_state is not None:
        torch.save(best_state, str(out_path))
    print(f"DONE! Saved pure state_dict -> {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB), best_val={best_val:.5f}")


if __name__ == "__main__":
    main()
