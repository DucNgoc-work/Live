import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

from avatars.wav2lip import audio as w2l_audio
from avatars.wav2lip.models.wav2lip import Wav2Lip


def load_coords(coords_path: Path, count: int, frame_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
    """Đọc coords.json ([x, y, w, h] hoặc [y1, y2, x1, x2]) và chuyển chuẩn sang (y1, y2, x1, x2) có pads=(0,10,0,0)."""
    h, w = frame_shape
    if coords_path.is_file():
        data = json.loads(coords_path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            out: List[Tuple[int, int, int, int]] = []
            for c in data:
                a, b, cw, ch = [int(v) for v in c]
                x1, y1, x2, y2 = a, b, a + cw, b + ch
                if x2 > w + 4 or y2 > h + 4 or cw <= 20 or ch <= 20:
                    y1, y2, x1, x2 = a, b, cw, ch
                scale = max(0.5, (y2 - y1) / 200.0)
                pb = int(round(10.0 * scale))
                y1 = max(0, min(h - 2, y1))
                y2 = max(y1 + 2, min(h, y2 + pb))
                x1 = max(0, min(w - 2, x1))
                x2 = max(x1 + 2, min(w, x2))
                out.append((y1, y2, x1, x2))
            return out
    box = (int(h * 0.15), int(h * 0.85), int(w * 0.2), int(w * 0.8))
    return [box] * count


def _blend_mouth_only_soft(frame: np.ndarray, pred_96: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    """Dán ngược vùng môi bằng mặt nạ elip mềm (cắt đáy 0.82 giữ nguyên đường cằm/hàm gốc sắc nét)."""
    y1, y2, x1, x2 = box
    fh, fw = y2 - y1, x2 - x1
    if fh < 16 or fw < 16:
        return frame
    pred_res = cv2.resize(pred_96, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
    mask = np.zeros((fh, fw), dtype=np.float32)
    cv2.ellipse(
        mask,
        (int(round(fw * 0.50)), int(round(fh * 0.72))),
        (max(6, int(round(fw * 0.27))), max(5, int(round(fh * 0.145)))),
        0, 0, 360, 1.0, -1,
    )
    mask[: int(round(fh * 0.55)), :] = 0.0
    mask[int(round(fh * 0.82)) :, :] = 0.0
    mask = cv2.GaussianBlur(mask, (9, 9), 0)[:, :, None]
    out = frame.copy()
    roi = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = np.clip(pred_res.astype(np.float32) * mask + roi * (1.0 - mask), 0, 255).astype(np.uint8)
    return out


def generate_silence_frames(
    avatar_dir: Path,
    checkpoint_path: Path,
    img_size: int = 96,
    device: str = "cpu",
) -> None:
    frames_dir = avatar_dir / "frames"
    video_path = avatar_dir / "source.mp4"
    out_dir = avatar_dir / "silence_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    if frames_dir.is_dir():
        img_paths = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")))
        for p in img_paths:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
    if not frames and video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    if not frames:
        raise RuntimeError(f"Không đọc được khung hình từ {frames_dir} hoặc {video_path}")

    coords = load_coords(avatar_dir / "coords.json", len(frames), frames[0].shape[:2])
    silent_wav = np.zeros(int(16000 * (len(frames) / 25.0 + 1.0)), dtype=np.float32)
    mel = w2l_audio.melspectrogram(silent_wav)

    if not checkpoint_path.is_file():
        for i, frame in enumerate(frames):
            cv2.imwrite(str(out_dir / f"{i:06d}.png"), frame)
        print(f"Chưa có checkpoint {checkpoint_path}, đã xuất {len(frames)} khung hình gốc vào {out_dir}")
        return

    model = Wav2Lip().to(device)
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()

    mel_step = 16
    mel_mult = 80.0 / 25.0
    with torch.inference_mode():
        for i, frame in enumerate(frames):
            y1, y2, x1, x2 = coords[i % len(coords)]
            face = cv2.resize(frame[y1:y2, x1:x2], (img_size, img_size), interpolation=cv2.INTER_AREA)
            face_masked = face.copy()
            face_masked[img_size // 2 :] = 0
            face_in = np.concatenate((face_masked, face), axis=2).astype(np.float32) / 255.0
            face_tensor = torch.from_numpy(np.transpose(face_in, (2, 0, 1))).unsqueeze(0).to(device)

            start = int(i * mel_mult)
            mel_chunk = mel[:, start : start + mel_step]
            if mel_chunk.shape[1] < mel_step:
                mel_chunk = np.pad(mel_chunk, ((0, 0), (0, mel_step - mel_chunk.shape[1])), mode="constant")
            mel_tensor = torch.from_numpy(mel_chunk.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

            pred = model(mel_tensor, face_tensor).detach().cpu().numpy()[0]
            pred = (np.transpose(pred, (1, 2, 0)) * 255.0).clip(0, 255).astype(np.uint8)
            out_frame = _blend_mouth_only_soft(frame, pred, (y1, y2, x1, x2))
            cv2.imwrite(str(out_dir / f"{i:06d}.png"), out_frame)

    print(f"Đã tạo {len(frames)} khung hình tĩnh Wav2Lip (Mouth-Only soft mask, strict=True) tại {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo khung hình trạng thái im lặng cho Wav2Lip avatar.")
    parser.add_argument("--avatar_dir", type=Path, required=True, help="Thư mục nhân vật (ví dụ data/avatars/minhthu)")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/wav2lip.pth"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    generate_silence_frames(args.avatar_dir, args.checkpoint, device=args.device)
