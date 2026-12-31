"""
Chuẩn bị dataset huấn luyện Ultralight (UNet 160x160 + HuBERT 50Hz) khớp 100% với avatars/ultralight_avatar.py.

Đầu ra trong <out_dir> (mặc định: training/ultralight/datasets/<avatar_id>/):
  - source_25cfr.mp4   : Video nguồn đã chuẩn hóa 25fps CFR
  - audio_16k.wav      : Âm thanh PCM 16kHz mono
  - hubert_50hz.npy    : Đặc trưng HuBERT [T_50hz, 1024] float32 (căn chỉnh 1-1 với frame 25fps)
  - crops_160/00000.jpg: Ảnh crop mặt/miệng 160x160 BGR (lõi [4:164, 4:164] của crop 168x168)
  - coords.pkl         : Tọa độ (x1, y1, x2, y2) đã lọc mượt Gaussian 7 frame
  - mask_preview.jpg   : Ảnh đối chiếu [crop gốc | ảnh che vùng miệng (5,5)-(154,149)]
  - meta.json          : Thông tin kiểm tra đồng bộ frame/audio

Ví dụ chạy (Colab GPU hoặc local):
  python training/ultralight/prepare_dataset.py --video data/avatars/minhthu/source.mp4 --avatar_id minhthu
  python training/ultralight/prepare_dataset.py --avatar_id all          # lần lượt mọi nhân vật có source.mp4
  python training/ultralight/prepare_dataset.py --avatar_id minhthu tam
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _clamp_box(x: int, y: int, w: int, h: int, fw: int, fh: int) -> list[int]:
    x1 = max(0, min(int(x), fw - 2))
    y1 = max(0, min(int(y), fh - 2))
    x2 = max(x1 + 2, min(int(x + w), fw))
    y2 = max(y1 + 2, min(int(y + h), fh))
    return [x1, y1, x2 - x1, y2 - y1]


def _smooth_boxes_xywh(boxes: list[list[int]], fw: int, fh: int, window: int = 7) -> list[list[int]]:
    n = len(boxes)
    if n < 3:
        return boxes
    arr = np.asarray(boxes, dtype=np.float32)
    half = max(1, window // 2)
    xs = np.arange(-half, half + 1, dtype=np.float32)
    w = np.exp(-0.5 * (xs / max(1.0, half * 0.6)) ** 2)
    w /= w.sum()
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = []
    for i in range(n):
        row = (padded[i : i + 2 * half + 1] * w[:, None]).sum(axis=0)
        out.append(_clamp_box(int(round(row[0])), int(round(row[1])), int(round(row[2])), int(round(row[3])), fw, fh))
    return out


def _normalize_video_and_audio(video_in: Path, out_mp4: Path, out_wav: Path, fps: int = 25) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Không tìm thấy FFmpeg trên PATH.")

    # FFmpeg 8.x dùng -fps_mode cfr; các bản FFmpeg cũ trên Colab/Ubuntu dùng -vsync cfr
    base_cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_in), "-r", str(fps)]
    tail_cmd = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(out_mp4)]
    proc = subprocess.run(base_cmd + ["-fps_mode", "cfr"] + tail_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        proc = subprocess.run(base_cmd + ["-vsync", "cfr"] + tail_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg chuẩn hóa video thất bại: {proc.stderr.strip()}")

    proc_a = subprocess.run(
        [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_in), "-vn",
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc_a.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size <= 44:
        raise RuntimeError(f"FFmpeg trích xuất audio 16kHz thất bại: {proc_a.stderr.strip()}")


def _load_wav_16k_float32(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    if sr != 16000 or ch != 1 or nf <= 0:
        raise ValueError(f"audio_16k.wav sai chuẩn (sr={sr}, ch={ch}, nf={nf})")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return np.clip(arr, -1.0, 1.0)


def _extract_hubert_50hz(speech_16k: np.ndarray, hubert_dir: str) -> np.ndarray:
    model_ref = hubert_dir if (hubert_dir and os.path.isdir(hubert_dir)) else "facebook/hubert-large-ls960-ft"
    print(f"[HuBERT] Trích xuất đặc trưng 50Hz từ: {model_ref}")
    try:
        from avatars.ultralight.audio2feature import Audio2Feature

        a2f = Audio2Feature(model_path=model_ref)
        feat = a2f.get_hubert_from_16k_speech(speech_16k)
        if isinstance(feat, torch.Tensor):
            feat = feat.detach().cpu().numpy()
        feat = np.asarray(feat, dtype=np.float32)
        if feat.ndim == 3:
            feat = feat[0]
        return feat
    except Exception as exc:
        print(f"[HuBERT] Fallback HF trực tiếp ({exc})")
        from transformers import HubertModel, Wav2Vec2Processor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = Wav2Vec2Processor.from_pretrained(model_ref)
        model = HubertModel.from_pretrained(model_ref).to(device).eval()
        inputs = processor(speech_16k, return_tensors="pt", sampling_rate=16000).input_values.to(device)
        with torch.no_grad():
            clip_len = 320 * 1000
            kernel, stride = 400, 320
            n_iter = inputs.shape[1] // clip_len
            expected_t = (inputs.shape[1] - (kernel - stride)) // stride
            parts = []
            for i in range(n_iter):
                s = i * clip_len
                e = s + clip_len - stride + kernel
                parts.append(model(inputs[:, s:e]).last_hidden_state[0].cpu())
            rem = inputs[:, n_iter * clip_len :]
            if rem.shape[1] >= kernel:
                parts.append(model(rem).last_hidden_state[0].cpu())
            ret = torch.cat(parts, dim=0)
            if ret.shape[0] < expected_t:
                ret = torch.nn.functional.pad(ret, (0, 0, 0, expected_t - ret.shape[0]))
            else:
                ret = ret[:expected_t]
            return ret.numpy().astype(np.float32)


def _try_init_landmark():
    required = [
        PROJECT_ROOT / "avatars" / "ultralight" / "face_detect_utils" / "mean_face.txt",
        PROJECT_ROOT / "models" / "scrfd_2.5g_kps.onnx",
        PROJECT_ROOT / "models" / "checkpoint_epoch_335.pth.tar",
    ]
    if not all(p.is_file() for p in required):
        return None
    try:
        prev_cwd = os.getcwd()
        os.chdir(PROJECT_ROOT)
        try:
            from avatars.ultralight.face_detect_utils.get_landmark import Landmark
            return Landmark()
        finally:
            os.chdir(prev_cwd)
    except Exception as exc:
        print(f"[Landmark] Không nạp được SCRFD+PFLD ({exc}) -> dùng Haar Cascade.")
        return None


def _try_init_haar():
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.isfile(xml):
            c = cv2.CascadeClassifier(xml)
            if not c.empty():
                return c
    return None


def _detect_ul_square(frame: np.ndarray, landmark, cascade, last_box):
    fh, fw = frame.shape[:2]
    if landmark is not None:
        try:
            lms, x1, y1 = landmark.detect_frame(frame)
            if lms is not None and len(lms) > 52:
                xmin = int(lms[1][0] + x1)
                ymin = int(lms[52][1] + y1)
                xmax = int(lms[31][0] + x1)
                width = xmax - xmin
                if width > 24:
                    return _clamp_box(xmin, ymin, width, width, fw, fh)
        except Exception:
            pass
    if cascade is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            # Ước lượng khung vuông nửa dưới mặt (mũi -> cằm) khi fallback Haar
            size = max(int(w * 0.85), int(h * 0.65))
            cx = int(x + w * 0.5)
            top = int(y + h * 0.38)
            return _clamp_box(cx - size // 2, top, size, size, fw, fh)
    if last_box is not None:
        return list(last_box)
    return _clamp_box(int(fw * 0.30), int(fh * 0.35), int(fw * 0.40), int(fw * 0.40), fw, fh)


def main() -> int:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset Ultralight (25fps CFR + HuBERT 50Hz + 160x160 crops)")
    parser.add_argument("--avatar_id", type=str, nargs="+", required=True, help="Một hay nhiều ID nhân vật, hoặc 'all'")
    parser.add_argument("--video", type=str, default="", help="Video nói chuyện (mặc định data/avatars/<id>/source.mp4)")
    parser.add_argument("--out_dir", type=str, default="", help="Thư mục lưu dataset (chỉ dùng khi chạy 1 nhân vật)")
    parser.add_argument("--hubert_dir", type=str, default=str(PROJECT_ROOT / "models" / "hubert-large-ls960-ft"))
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--img_size", type=int, default=168)
    args = parser.parse_args()

    ids = args.avatar_id
    if "all" in ids:
        base = PROJECT_ROOT / "data" / "avatars"
        ids = sorted(d.name for d in base.iterdir() if (d / "source.mp4").is_file())
    if not ids:
        parser.error("Không có nhân vật nào có source.mp4")
    if len(ids) > 1 and (args.video or args.out_dir):
        parser.error("--video và --out_dir chỉ dùng khi chạy 1 nhân vật")

    failed = []
    for aid in ids:
        print(f"===== {aid} =====", flush=True)
        try:
            prepare_one(aid, args)
        except Exception as exc:
            failed.append(aid)
            print(f"[LỖI] {aid}: {exc}")
    print(f"Xong {len(ids) - len(failed)}/{len(ids)} nhân vật" + (f", lỗi: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def prepare_one(avatar_id: str, args: argparse.Namespace) -> None:
    video_in = Path(args.video or PROJECT_ROOT / "data" / "avatars" / avatar_id / "source.mp4").resolve()
    if not video_in.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_in}")

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (PROJECT_ROOT / "training" / "ultralight" / "datasets" / avatar_id)
    crops_dir = out_dir / "crops_160"
    out_dir.mkdir(parents=True, exist_ok=True)
    if crops_dir.is_dir():
        shutil.rmtree(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    norm_mp4 = out_dir / "source_25cfr.mp4"
    audio_wav = out_dir / "audio_16k.wav"
    print(f"[1/4] Chuẩn hóa video {args.fps}fps CFR & trích xuất PCM 16kHz mono...")
    _normalize_video_and_audio(video_in, norm_mp4, audio_wav, fps=args.fps)

    print("[2/4] Trích xuất đặc trưng âm thanh HuBERT 50Hz...")
    speech_16k = _load_wav_16k_float32(audio_wav)
    hubert_50hz = _extract_hubert_50hz(speech_16k, args.hubert_dir)
    np.save(str(out_dir / "hubert_50hz.npy"), hubert_50hz)

    print("[3/4] Detect landmark & cắt ảnh vuông 168x168 -> lõi 160x160 BGR...")
    cap = cv2.VideoCapture(str(norm_mp4))
    landmark = _try_init_landmark()
    cascade = _try_init_haar()
    detector_name = "scrfd_pfld" if landmark is not None else ("haar" if cascade is not None else "fallback")

    frames_raw = []
    boxes_xywh = []
    last_box = None
    frame_size = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_size = (frame.shape[1], frame.shape[0])
        frames_raw.append(frame)
        box = _detect_ul_square(frame, landmark, cascade, last_box)
        last_box = box
        boxes_xywh.append(box)
    cap.release()

    if not frames_raw:
        raise RuntimeError("Video sau chuẩn hóa không có khung hình nào!")

    boxes_xywh = _smooth_boxes_xywh(boxes_xywh, frame_size[0], frame_size[1], window=7)
    coords_xyxy = []
    preview_pair = None
    for idx, (frame, (x, y, w, h)) in enumerate(zip(frames_raw, boxes_xywh)):
        crop = frame[y : y + h, x : x + w]
        if crop.size == 0:
            crop = frame
        c168 = cv2.resize(crop, (int(args.img_size), int(args.img_size)), interpolation=cv2.INTER_AREA)
        if c168.shape[0] != 168 or c168.shape[1] != 168:
            c168 = cv2.resize(c168, (168, 168), interpolation=cv2.INTER_AREA)
        inner_160 = c168[4:164, 4:164].copy()
        cv2.imwrite(str(crops_dir / f"{idx:05d}.jpg"), inner_160, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        coords_xyxy.append((int(x), int(y), int(x + w), int(y + h)))
        if idx == len(frames_raw) // 2:
            masked = inner_160.copy()
            cv2.rectangle(masked, (5, 5), (154, 149), (0, 0, 0), -1)
            preview_pair = np.hstack([inner_160, masked])

    with open(out_dir / "coords.pkl", "wb") as f:
        pickle.dump(coords_xyxy, f)
    if preview_pair is not None:
        cv2.imwrite(str(out_dir / "mask_preview.jpg"), preview_pair)

    audio_dur = len(speech_16k) / 16000.0
    video_dur = len(frames_raw) / float(args.fps)
    expected_hubert = int(round(audio_dur * 50.0))
    meta = {
        "avatar_id": avatar_id,
        "fps": int(args.fps),
        "detector": detector_name,
        "num_frames": len(frames_raw),
        "crop_size": [160, 160],
        "outer_crop_size": [168, 168],
        "mask_rect": [5, 5, 154, 149],
        "audio_sample_rate": 16000,
        "audio_duration_s": round(audio_dur, 4),
        "video_duration_s": round(video_dur, 4),
        "hubert_shape": list(hubert_50hz.shape),
        "expected_hubert_steps": expected_hubert,
        "coord_mode": "landmark" if detector_name == "scrfd_pfld" else "full_face",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[4/4] Hoàn tất chuẩn bị dataset:")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"      -> Xem trước mặt nạ: {out_dir / 'mask_preview.jpg'}")


if __name__ == "__main__":
    sys.exit(main())
