"""Train checkpoint Ultralight cho 1 nhân vật (cần data/avatars/<id>/source.mp4 CÓ TIẾNG nói đồng bộ).

Ultralight-Digital-Human KHÔNG có checkpoint pretrained dùng chung: mỗi nhân vật phải train riêng
từ video của chính người đó (khuyến nghị 3-5 phút, mặt chính diện, nói liên tục).

Chạy:
  venv\\Scripts\\python.exe train_ultralight.py chinh --epochs 200
  venv\\Scripts\\python.exe train_ultralight.py --all
Kết quả: models/ultralight/<id>.pth (được ultralight_avatar.py đọc tự động).
"""
import argparse
import os
import time

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from avatars.ultralight.unet import Model
from avatars.ultralight.audio2feature import Audio2Feature
from avatars.ultralight_avatar import UltralightAvatar

AVATARS = ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]


def load_audio_16k(video_path: str) -> np.ndarray:
    c = av.open(video_path)
    if not c.streams.audio:
        raise RuntimeError(f"{video_path} không có luồng âm thanh")
    rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks = []
    for fr in c.decode(audio=0):
        for r in rs.resample(fr):
            chunks.append(r.to_ndarray().reshape(-1))
    c.close()
    return np.concatenate(chunks).astype(np.float32)


def video_fps(video_path: str) -> float:
    c = av.open(video_path)
    fps = float(c.streams.video[0].average_rate)
    c.close()
    return fps


def build_data(avatar_id: str, device: str):
    # Dùng chính BaseAvatar để lấy khung + hộp mặt -> khớp 100% với lúc suy luận
    av_obj = UltralightAvatar(avatar_id=avatar_id)
    src = av_obj.source_video
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Thiếu {src}")
    fps = video_fps(src)
    speech = load_audio_16k(src)
    print(f"[{avatar_id}] {len(av_obj.frames)} khung @ {fps}fps, audio {len(speech)/16000:.1f}s")

    a2f = Audio2Feature()
    hub = a2f.get_hubert_from_16k_speech(speech).numpy()  # [T,1024] @50Hz
    del a2f
    torch.cuda.empty_cache()

    faces, auds = [], []
    for i, fr in enumerate(av_obj.frames):
        y1, y2, x1, x2 = av_obj.get_face_yxyx(i, fr.shape[:2])
        faces.append(cv2.resize(fr[y1:y2, x1:x2], (168, 168), interpolation=cv2.INTER_AREA))
        center = int(i * 50 / fps)
        l, r = center - 16, center + 16
        w = hub[max(0, l):min(len(hub), r)]
        w = np.pad(w, ((max(0, -l), max(0, r - len(hub))), (0, 0)))
        # 16 hàng HuBERT [center-8, center+8) — ultralight_avatar.py cắt đúng cửa sổ này khi suy luận
        auds.append(w[8:24].reshape(16, 32, 32))
    return np.stack(faces), np.stack(auds).astype(np.float32)


def make_batch(faces, auds, idx, device):
    """Ảnh tham chiếu PHẢI là khung KHÁC khung đích. Nếu đưa chính khung đích làm tham chiếu,
    mạng chỉ học cách chép lại ảnh và bỏ qua hoàn toàn âm thanh (miệng không nhép theo tiếng)."""
    imgs, masks, refs = [], [], []
    n = len(faces)
    for i in idx:
        ox, oy = np.random.randint(0, 9, 2)
        j = int((i + np.random.randint(5, max(6, n - 5))) % n)
        real = faces[i][oy:oy + 160, ox:ox + 160].copy()
        masked = real.copy()
        cv2.rectangle(masked, (5, 5), (155, 150), (0, 0, 0), -1)
        imgs.append(real)
        masks.append(masked)
        refs.append(faces[j][oy:oy + 160, ox:ox + 160])
    ref = torch.from_numpy(np.stack(refs)).permute(0, 3, 1, 2).float().div(255).to(device)
    real = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255).to(device)
    masked = torch.from_numpy(np.stack(masks)).permute(0, 3, 1, 2).float().div(255).to(device)
    a = torch.from_numpy(auds[idx]).to(device)
    return real, torch.cat([ref, masked], dim=1), a


def train(avatar_id: str, epochs: int, batch: int, lr: float, out_dir: str, train_frac: float = 1.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    faces, auds = build_data(avatar_id, device)
    n = max(batch, int(len(faces) * min(1.0, max(0.1, train_frac))))
    faces, auds = faces[:n], auds[:n]
    # Tăng trọng số vùng miệng để mạng bám theo âm thanh thay vì chỉ học vùng da tĩnh
    w_mouth = torch.ones((1, 1, 160, 160), device=device)
    w_mouth[:, :, 84:146, 36:124] = 4.0
    net = Model(6, mode="hubert").to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            real, inp, a = make_batch(faces, auds, idx, device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                pred = net(inp, a)
            loss = ((pred.float() - real).abs() * w_mouth).sum() / (w_mouth.sum() * 3 * real.shape[0])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(idx)
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"[{avatar_id}] epoch {ep}/{epochs} L1={tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{avatar_id}.pth")
    torch.save(net.state_dict(), out)
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("avatar", nargs="?", default="chinh")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=os.path.join("models", "ultralight"))
    ap.add_argument("--train-frac", type=float, default=1.0, help="Chỉ train phần đầu video, chừa phần cuối để đánh giá")
    args = ap.parse_args()
    for a in (AVATARS if args.all else [args.avatar]):
        try:
            train(a, args.epochs, args.batch, args.lr, args.out, args.train_frac)
        except Exception as e:
            print(f"[{a}] BỎ QUA: {e}")
