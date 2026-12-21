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
    h, w = frame_shape
    if coords_path.is_file():
        data = json.loads(coords_path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return [tuple(map(int, c)) for c in data]
    # Dự phòng vùng trung tâm nếu chưa có coords.json
    box = (int(h * 0.15), int(h * 0.85), int(w * 0.2), int(w * 0.8))
    return [box] * count


def generate_silence_frames(
    avatar_dir: Path,
    checkpoint_path: Path,
    img_size: int = 96,
    device: str = "cpu",
) -> None:
    video_path = avatar_dir / "source.mp4"
    out_dir = avatar_dir / "silence_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Không đọc được khung hình từ {video_path}")

    coords = load_coords(avatar_dir / "coords.json", len(frames), frames[0].shape[:2])
    silent_wav = np.zeros(int(16000 * (len(frames) / 25.0 + 1.0)), dtype=np.float32)
    mel = w2l_audio.melspectrogram(silent_wav)

    if not checkpoint_path.is_file():
        for i, frame in enumerate(frames):
            cv2.imwrite(str(out_dir / f"{i:06d}.png"), frame)
        print(f"Chưa có checkpoint {checkpoint_path}, đã xuất {len(frames)} khung hình gốc vào {out_dir}")
        return

    model = Wav2Lip().to(device)
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    state = ckpt.get("state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    mel_step = 16
    mel_mult = 80.0 / 25.0
    with torch.no_grad():
        for i, frame in enumerate(frames):
            y1, y2, x1, x2 = coords[i % len(coords)]
            face = cv2.resize(frame[y1:y2, x1:x2], (img_size, img_size))
            face_masked = face.copy()
            face_masked[img_size // 2:] = 0
            face_in = np.concatenate((face_masked, face), axis=2) / 255.0
            face_tensor = torch.FloatTensor(np.transpose(face_in, (2, 0, 1))).unsqueeze(0).to(device)

            start = int(i * mel_mult)
            mel_chunk = mel[:, start:start + mel_step]
            if mel_chunk.shape[1] < mel_step:
                mel_chunk = np.pad(mel_chunk, ((0, 0), (0, mel_step - mel_chunk.shape[1])), mode="constant")
            mel_tensor = torch.FloatTensor(mel_chunk).unsqueeze(0).unsqueeze(0).to(device)

            pred = model(mel_tensor, face_tensor).cpu().numpy()[0]
            pred = (np.transpose(pred, (1, 2, 0)) * 255.0).clip(0, 255).astype(np.uint8)
            out_frame = frame.copy()
            out_frame[y1:y2, x1:x2] = cv2.resize(pred, (x2 - x1, y2 - y1))
            cv2.imwrite(str(out_dir / f"{i:06d}.png"), out_frame)

    print(f"Đã tạo {len(frames)} khung hình tĩnh Wav2Lip tại {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo khung hình trạng thái im lặng cho Wav2Lip avatar.")
    parser.add_argument("--avatar_dir", type=Path, required=True, help="Thư mục nhân vật (ví dụ data/avatars/phuongloan)")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/wav2lip.pth"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    generate_silence_frames(args.avatar_dir, args.checkpoint, device=args.device)
