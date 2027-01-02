"""
Huấn luyện Ultralight riêng cho từng nhân vật từ dữ liệu của prepare_dataset.py.

  python training/ultralight/train_ultralight.py --avatar_id minhthu
  python training/ultralight/train_ultralight.py --avatar_id all --resume
  python training/ultralight/train_ultralight.py --avatar_id all --verify-only

Ghi ra data/avatars/<id>/ultralight/ultralight.pth và meta.json. Chỉ thay file đang dùng khi bản mới nạp được strict=True,
chạy không có NaN/Inf và miệng thật sự nghe theo âm thanh; bản cũ giữ lại ở ultralight.pth.bak.
Trong lúc chạy, bản tốt nhất nằm ở data/ultralight_train/<id>/best.pth và last.pth (để --resume).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from avatars.ultralight import core
from avatars.ultralight.unet import Model

ALL_IDS = ("chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "thu")
DATA_ROOT = ROOT / "data" / "ultralight_train"
EPOCHS = {"real_video": 80, "musetalk_bootstrap": 50}
MOUTH = (slice(35, 130), slice(20, 140))  # môi, răng, khoang miệng trong ô 160x160


def auto_batch(device: str) -> int:
    if device != "cuda":
        return 8
    # Trên Windows mem_get_info không tính phần chương trình khác đang giữ; chọn lô quá lớn sẽ tràn sang RAM và chậm gấp 6 lần
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        free = float(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        free = torch.cuda.mem_get_info()[0] / 1024 ** 3
    return 32 if free >= 6.5 else 16 if free >= 3.5 else 8


class Batches:
    """Toàn bộ dữ liệu nằm sẵn trên thiết bị (uint8 + float16), ghép lô ngay tại đó."""

    def __init__(self, d: dict, device: str, rng: np.random.Generator):
        self.dev, self.rng = device, rng
        put = lambda a: torch.from_numpy(a).to(device)
        self.targets, self.windows = put(d["targets"]), put(d["windows"])
        self.bases = put(d["bases"])
        self.base_idx = d["base_idx"]
        self.bootstrap = len(d["bases"]) > 0
        segs = np.unique(d["segment"])
        # Tách theo cả câu: khung cạnh nhau gần như giống hệt, nếu tách lẻ từng khung thì điểm kiểm tra sẽ đẹp giả
        val = set(np.round(np.linspace(0, len(segs) - 1, max(1, round(0.1 * len(segs))) + 2)[1:-1]).astype(int).tolist())
        is_val = np.isin(d["segment"], [segs[i] for i in val])
        self.train, self.val = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        self.val_ref = np.random.default_rng(1).choice(self.val, len(self.val))

    def _img(self, src: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        return src[torch.from_numpy(np.asarray(idx)).to(self.dev)].permute(0, 3, 1, 2).contiguous().float() / 255.0  # không contiguous thì tích chập chậm gấp 4 lần

    def get(self, idx: np.ndarray, train: bool, refs: np.ndarray | None = None):
        gt = self._img(self.targets, idx)
        if self.bootstrap:
            # Đúng như lúc suy luận: ảnh tham chiếu và ảnh che đều từ khung nền gốc, miệng đích chỉ suy ra được từ âm thanh
            own = self._img(self.bases, self.base_idx[idx])
            ref = own
            if train:
                other = self._img(self.bases, self.rng.integers(0, len(self.bases), len(idx)))
                ref = torch.where(torch.rand(len(idx), 1, 1, 1, device=self.dev) < 0.25, other, own)
            masked = core.mask_mouth(own)
        else:
            # Ảnh tham chiếu phải là khung khác, nếu trùng khung đích thì mạng chép miệng và bỏ qua âm thanh
            ref = self._img(self.targets, self.rng.choice(self.train, len(idx)) if train else refs)
            masked = core.mask_mouth(gt)
        aud = self.windows[torch.from_numpy(idx).to(self.dev)].float().view(-1, 2 * core.CONTEXT, 32, 32)
        return torch.cat([ref, masked], 1), aud, gt


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    pool = lambda t: F.avg_pool2d(t, 7, 1)
    ma, mb = pool(a), pool(b)
    va, vb, cov = pool(a * a) - ma * ma, pool(b * b) - mb * mb, pool(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))).mean()


def build_perceptual(device: str):
    """Đặc trưng ResNet18 (ImageNet) đã có sẵn trong models/face-parse-bisent. Không có file thì chỉ dùng SSIM."""
    path = core.MODELS_DIR / "face-parse-bisent" / "resnet18-5c106cde.pth"
    if not path.is_file() or not core.file_sha256(path).startswith("5c106cde"):
        return None
    from torchvision.models import resnet18

    net = resnet18()
    # File torchvision chính thức ở định dạng cũ không đọc được bằng weights_only; an toàn vì đã khớp mã băm ở trên
    net.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=False))
    net = net.to(device).eval().requires_grad_(False)
    stem, l1, l2 = torch.nn.Sequential(net.conv1, net.bn1, net.relu), torch.nn.Sequential(net.maxpool, net.layer1), net.layer2
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))

    def loss(pred, gt):
        x = (torch.cat([pred, gt]).flip(1) - mean) / std
        total = 0.0
        for layer in (stem, l1, l2):
            x = layer(x)
            p, g = x.chunk(2)
            total = total + (p - g).abs().mean()
        return total / 3.0

    return loss


def recon_loss(pred, gt, percep):
    mouth_p, mouth_g = pred[:, :, MOUTH[0], MOUTH[1]], gt[:, :, MOUTH[0], MOUTH[1]]
    loss = (pred - gt).abs().mean() + 2.0 * (mouth_p - mouth_g).abs().mean() + 0.1 * (1.0 - ssim(mouth_p, mouth_g))
    return loss if percep is None else loss + 0.05 * percep(pred, gt)


@torch.inference_mode()
def validate(model, data: Batches, bs: int) -> dict:
    """val_loss: sai số L1 vùng miệng (0..1) ở những câu chưa học. wrong_audio: cùng khung đó nhưng đưa nhầm tiếng."""
    model.eval()
    right = wrong = copy = 0.0
    shifted = np.roll(data.val, len(data.val) // 2)
    for s in range(0, len(data.val), bs):
        idx = data.val[s : s + bs]
        x, aud, gt = data.get(idx, False, data.val_ref[s : s + bs])
        bad = data.windows[torch.from_numpy(shifted[s : s + bs]).to(data.dev)].float().view_as(aud)
        m = (slice(None), slice(None), *MOUTH)
        right += float((model(x, aud)[m] - gt[m]).abs().mean()) * len(idx)
        wrong += float((model(x, bad)[m] - gt[m]).abs().mean()) * len(idx)
        copy += float((x[:, :3][m] - gt[m]).abs().mean()) * len(idx)
    n = len(data.val)
    return {"val_loss": right / n, "wrong_audio": wrong / n, "copy_base": copy / n}


@torch.inference_mode()
def response(model, data: Batches) -> float:
    idx = data.val[np.linspace(0, len(data.val) - 1, 48).astype(int)]
    x, aud, _ = data.get(idx, False, data.val_ref[np.linspace(0, len(data.val) - 1, 48).astype(int)])
    return core.audio_response(model, x[:, :3], aud)


@torch.inference_mode()
def save_preview(model, data: Batches, path: Path) -> None:
    sel = np.linspace(0, len(data.val) - 1, 8).astype(int)
    x, aud, gt = data.get(data.val[sel], False, data.val_ref[sel])
    rows = torch.cat([x[:, :3], model(x, aud).float(), gt], 3).permute(0, 2, 3, 1).clamp(0, 1).mul(255).byte().cpu().numpy()
    cv2.imwrite(str(path), np.hstack([np.vstack(rows[:4]), np.vstack(rows[4:])]))


def train_one(aid: str, args) -> dict:
    folder = Path(args.dataset_dir).resolve() if args.dataset_dir else DATA_ROOT / aid
    if not (folder / "dataset.npz").is_file():
        raise FileNotFoundError(f"Chưa có {folder / 'dataset.npz'}, hãy chạy prepare_dataset.py --avatar_id {aid}")
    info = core.read_json(folder / "meta.json")
    upright = bool(info.get("upright", False))
    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    epochs = args.epochs or EPOCHS.get(info.get("source_type"), 60)
    bs = args.batch_size or auto_batch(device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with np.load(folder / "dataset.npz") as z:
        data = Batches({k: z[k] for k in z.files}, device, rng)

    model = Model(6, mode=core.AUDIO_MODE).to(device)
    percep = build_perceptual(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    start, best, best_epoch, stats = 0, math.inf, 0, {}
    last, best_pth = folder / "last.pth", folder / "best.pth"
    if args.resume and last.is_file():
        ck = torch.load(str(last), map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_epoch, stats = ck["epoch"], ck["best"], ck["best_epoch"], ck["stats"]
        if ck.get("upright", False) != upright or (folder / "dataset.npz").stat().st_mtime > last.stat().st_mtime:  # dữ liệu đã dựng lại: học tiếp từ trọng số cũ nhưng điểm cũ không còn so được
            best, best_epoch, stats = math.inf, 0, {}
        for g in opt.param_groups:
            g["initial_lr"] = args.lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr * 0.02, last_epoch=start - 1 if start else -1)
        print(f"  Học tiếp từ lượt {start}, val tốt nhất {best:.5f}")
    print(f"=== {aid} | {info.get('source_type')} | học {len(data.train)} khung, kiểm tra {len(data.val)} khung | {epochs} lượt | lô {bs} | {device} "
          f"| perceptual={'ResNet18' if percep else 'không'} + SSIM ===", flush=True)

    t0 = time.perf_counter()
    for epoch in range(start + 1, epochs + 1):
        model.train()
        order, total, steps = rng.permutation(data.train), 0.0, 0
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            if len(idx) < 2:  # BatchNorm cần ít nhất 2 mẫu
                continue
            x, aud, gt = data.get(idx, True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                pred = model(x, aud)
            loss = recon_loss(pred.float(), gt, percep)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss thành NaN/Inf ở lượt {epoch}.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach())
            steps += 1
        sched.step()
        v = validate(model, data, bs)
        if v["val_loss"] < best:
            best, best_epoch, stats = v["val_loss"], epoch, {**v, "train_loss": total / steps}
            torch.save({"state_dict": model.state_dict(), "coord_mode": "landmark", "epochs": epoch, "best_loss": best, "upright": upright}, best_pth)
        if epoch % 5 == 0 or epoch == epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
                        "best_epoch": best_epoch, "stats": stats, "upright": upright}, last)
        if epoch <= 2 or epoch % 5 == 0 or epoch == epochs:
            print(f"  lượt {epoch:3d}/{epochs} | học {total / steps:.4f} | val {v['val_loss']:.5f} | nhầm tiếng {v['wrong_audio']:.5f} | "
                  f"chép nền {v['copy_base']:.5f} | tốt nhất {best:.5f} (lượt {best_epoch}) | {time.perf_counter() - t0:.0f}s", flush=True)

    # Kiểm tra bản tốt nhất rồi mới đưa vào chỗ server đọc
    model, _ = core.load_ultralight_checkpoint(best_pth, device=device)
    resp = response(model, data)
    save_preview(model, data, folder / "val_preview.jpg")
    result = {
        "avatar_id": aid, "audio_mode": core.AUDIO_MODE, "img_size": core.IMG_SIZE, "epochs": epochs, "best_epoch": best_epoch,
        "final_loss": round(best, 6), "val_wrong_audio": round(stats["wrong_audio"], 6), "val_copy_base": round(stats["copy_base"], 6),
        "audio_response": round(resp, 4), "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "upright": upright, "source_type": info.get("source_type", ""), "source_seconds": info.get("seconds"), "train_s": round(time.perf_counter() - t0), "sha256": "",
    }
    if resp < core.MIN_AUDIO_RESPONSE or stats["wrong_audio"] < 1.05 * best:
        raise RuntimeError(f"Bản huấn luyện của '{aid}' chưa nghe theo âm thanh (phản ứng {resp:.3f}, val đúng tiếng {best:.4f}, nhầm tiếng "
                           f"{stats['wrong_audio']:.4f}). Không đưa vào sử dụng; bản này còn ở {best_pth}")
    out = Path(args.out_path).resolve() if args.out_path else core.avatar_weight_path(aid)
    install(best_pth, out, result)
    save_quiet_window(folder / "dataset.npz", out.parent / "quiet.npy")
    print(f"  Đã lưu {out} | phản ứng âm thanh {resp:.3f} | {result['train_s']}s", flush=True)
    return result


def save_quiet_window(dataset: Path, out: Path) -> None:
    """
    Lưu cửa sổ HuBERT gần im lặng nhất của tập huấn luyện. Im lặng tuyệt đối (toàn số 0) không có trong tập,
    đưa thẳng vào thì một số nhân vật vẫn hé miệng; cửa sổ thật này làm môi khép như lúc học.
    """
    from avatars.ultralight.audio2feature import Audio2Feature

    windows = np.load(dataset)["windows"].astype(np.float32)
    feat, pad = core.sentence_hubert(Audio2Feature(model_path=str(core.HUBERT_DIR)), np.zeros(16000, np.float32))
    zero = core.hubert_window(feat, pad, 12).reshape(-1)
    np.save(out, windows[int(np.argmin(np.linalg.norm(windows - zero, axis=1)))].reshape(2 * core.CONTEXT, 32, 32))


def install(src: Path, out: Path, meta: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        shutil.copy2(out, f"{out}.bak")
        old_meta = out.parent / "meta.json"
        if old_meta.is_file():
            shutil.copy2(old_meta, f"{old_meta}.bak")
    tmp = out.with_suffix(".tmp")
    shutil.copy2(src, tmp)
    meta["sha256"] = core.file_sha256(tmp)
    os.replace(tmp, out)
    (out.parent / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Huấn luyện Ultralight theo từng nhân vật")
    ap.add_argument("--avatar_id", nargs="+", default=["all"])
    ap.add_argument("--epochs", type=int, default=0, help="0 = tự chọn: 80 cho video thật, 50 cho dữ liệu MuseTalk")
    ap.add_argument("--batch-size", "--batch_size", type=int, default=0, help="0 = tự chọn theo VRAM trống")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dataset_dir", default="", help="Mặc định data/ultralight_train/<id> (chỉ dùng khi chạy 1 nhân vật)")
    ap.add_argument("--out_path", default="", help="Mặc định data/avatars/<id>/ultralight/ultralight.pth")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="Chỉ kiểm định trọng số đang có")
    args = ap.parse_args()
    ids = list(ALL_IDS) if "all" in args.avatar_id else args.avatar_id
    if len(ids) > 1 and (args.dataset_dir or args.out_path):
        ap.error("--dataset_dir và --out_path chỉ dùng khi chạy 1 nhân vật")
    failed = []
    if not args.verify_only:
        for aid in ids:
            try:
                train_one(aid, args)
            except Exception as exc:
                print(f"[LỖI] {aid}: {exc}", flush=True)
                failed.append(aid)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    rc = subprocess.run([sys.executable, str(Path(__file__).with_name("verify_ultralight_weights.py")), "--avatar_id", *ids]).returncode
    return 1 if failed or rc else 0


if __name__ == "__main__":
    sys.exit(main())
