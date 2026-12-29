import argparse
import json
import os
import shutil
import uuid

import cv2
import numpy as np


def _smooth_coords(coords: list[list[int]], window: int = 9) -> list[list[int]]:
    """Lọc mượt tọa độ khung mặt theo trục thời gian để khẩu hình và cằm không bị rung/nhảy."""
    n = len(coords)
    if n < 3:
        return coords
    arr = np.asarray(coords, dtype=np.float32)
    half = max(1, window // 2)
    # Trọng số Gaussian nhẹ giúp giữ sát chuyển động đầu mà triệt tiêu nhiễu rung
    xs = np.arange(-half, half + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (xs / max(1.0, half * 0.6)) ** 2)
    weights /= weights.sum()

    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    for i in range(n):
        out[i] = (padded[i : i + 2 * half + 1] * weights[:, None]).sum(axis=0)
    return [[int(round(v)) for v in row] for row in out]


def _try_load_s3fd():
    """Nạp bộ phát hiện mặt S3FD chuẩn huấn luyện của Wav2Lip nếu có models/s3fd.pth."""
    s3fd_path = os.path.join("models", "s3fd.pth")
    if not os.path.isfile(s3fd_path):
        return None
    try:
        import torch
        from avatars.wav2lip.face_detection.detection.sfd.net_s3fd import s3fd

        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = s3fd()
        net.load_state_dict(torch.load(s3fd_path, map_location=device, weights_only=False))
        net.to(device).eval()
        return net, device
    except Exception:
        return None


def _detect_s3fd_box(frame: np.ndarray, s3fd_pack) -> list[int] | None:
    net, device = s3fd_pack
    from avatars.wav2lip.face_detection.detection.sfd.detect import detect
    from avatars.wav2lip.face_detection.detection.sfd.bbox import nms

    fh, fw = frame.shape[:2]
    scale = min(1.0, 360.0 / float(max(fh, fw)))
    small = cv2.resize(frame, (max(16, int(fw * scale)), max(16, int(fh * scale)))) if scale < 1.0 else frame
    bboxes = detect(net, small, device=device)
    if bboxes is None or len(bboxes) == 0:
        return None
    keep = nms(bboxes, 0.3)
    valid = [b for b in bboxes[keep, :] if b[-1] > 0.5]
    if not valid:
        return None
    best = max(valid, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    x1 = max(0, int(round(best[0] / scale)))
    y1 = max(0, int(round(best[1] / scale)))
    x2 = min(fw, int(round(best[2] / scale)))
    y2 = min(fh, int(round(best[3] / scale)))
    if x2 - x1 > 24 and y2 - y1 > 24:
        return [x1, y1, x2 - x1, y2 - y1]
    return None


def _interpolate_keyframe_boxes(total: int, key_boxes: dict[int, list[int]], fallback_box: list[int]) -> list[list[int]]:
    if not key_boxes:
        return [list(fallback_box) for _ in range(total)]
    keys = sorted(key_boxes.keys())
    result = []
    for idx in range(total):
        if idx in key_boxes:
            result.append(list(key_boxes[idx]))
        elif idx < keys[0]:
            result.append(list(key_boxes[keys[0]]))
        elif idx > keys[-1]:
            result.append(list(key_boxes[keys[-1]]))
        else:
            # Nội suy tuyến tính giữa 2 keyframe liền kề
            lo = max(k for k in keys if k < idx)
            hi = min(k for k in keys if k > idx)
            t = (idx - lo) / float(hi - lo)
            b0 = key_boxes[lo]
            b1 = key_boxes[hi]
            result.append([int(round(b0[j] * (1.0 - t) + b1[j] * t)) for j in range(4)])
    return result


def compute_smooth_coords_for_frames(frame_paths: list[str], s3fd_pack=None, stride: int = 5) -> list[list[int]]:
    """Tính coords.json mượt chuẩn S3FD (tự nội suy & lọc Gaussian 9 khung, fallback Haar nếu thiếu S3FD)."""
    if not frame_paths:
        return []
    first = cv2.imread(frame_paths[0])
    fh, fw = first.shape[:2]
    default_box = [int(fw * 0.25), int(fh * 0.15), int(fw * 0.5), int(fh * 0.55)]

    if s3fd_pack is None:
        s3fd_pack = _try_load_s3fd()

    if s3fd_pack is not None:
        key_indices = sorted(set(list(range(0, len(frame_paths), max(1, stride))) + [len(frame_paths) - 1]))
        key_boxes: dict[int, list[int]] = {}
        for idx in key_indices:
            img = cv2.imread(frame_paths[idx])
            if img is None:
                continue
            box = _detect_s3fd_box(img, s3fd_pack)
            if box is not None:
                key_boxes[idx] = box
        if key_boxes:
            raw = _interpolate_keyframe_boxes(len(frame_paths), key_boxes, default_box)
            return _smooth_coords(raw, window=9)

    # Fallback Haar Cascade (có lọc mượt 9 khung)
    cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.isfile(xml_path):
            cand = cv2.CascadeClassifier(xml_path)
            if not cand.empty():
                cascade = cand

    coords = []
    last_box = None
    for p in frame_paths:
        frame = cv2.imread(p)
        if frame is None:
            coords.append(last_box or default_box)
            continue
        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                last_box = [int(x), int(y), int(w), int(h)]
        coords.append(last_box or default_box)
    return _smooth_coords(coords, window=9)


def generate_avatar(video_path: str, avatar_id: str = "mai", fps: int = 25):
    """
    Tạo dữ liệu avatar từ video chuẩn 25 FPS:
    - frames/*.jpg (không watermark)
    - coords.json (chuẩn S3FD + lọc mượt chống rung cằm/môi)
    - blend_masks.npz (mặt nạ hòa trộn mượt vùng miệng/cằm)
    - latents.pt (FP16 MuseTalk VAE latents nếu có models/sd-vae-ft-mse)
    - ref.wav (giọng gốc sạch mono 24kHz, 6-12s)

    Dữ liệu cũ chỉ được thay thế sau khi xử lý video thành công.
    """
    if (
        not avatar_id
        or avatar_id in (".", "..")
        or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in avatar_id)
    ):
        raise ValueError("Avatar ID không hợp lệ.")

    avatar_dir = os.path.join("data", "avatars", avatar_id)
    video_path = os.path.abspath(video_path)

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    os.makedirs(avatar_dir, exist_ok=True)

    token = uuid.uuid4().hex
    temp_frames = os.path.join(avatar_dir, f".frames_build_{token}")
    temp_coords = os.path.join(avatar_dir, f".coords_build_{token}.json")
    temp_masks = os.path.join(avatar_dir, f".masks_build_{token}.npz")
    temp_latents = os.path.join(avatar_dir, f".latents_build_{token}.pt")

    frames_dir = os.path.join(avatar_dir, "frames")
    coords_path = os.path.join(avatar_dir, "coords.json")
    masks_path = os.path.join(avatar_dir, "blend_masks.npz")
    latents_path = os.path.join(avatar_dir, "latents.pt")

    old_frames = os.path.join(avatar_dir, f".frames_previous_{token}")
    old_coords = os.path.join(avatar_dir, f".coords_previous_{token}")
    old_masks = os.path.join(avatar_dir, f".masks_previous_{token}.npz")
    old_latents = os.path.join(avatar_dir, f".latents_previous_{token}.pt")

    backups = []
    installed = []

    try:
        from utils.avatar_prep import (
            extract_video_frames_25fps,
            generate_blend_masks,
            precompute_musetalk_latents,
            update_preview_jpg,
        )

        frame_paths = extract_video_frames_25fps(video_path, temp_frames, fps=fps)
        idx = len(frame_paths)

        if idx == 0:
            raise ValueError("Video không có khung hình hợp lệ.")

        coords = compute_smooth_coords_for_frames(frame_paths, stride=5)

        with open(temp_coords, "w", encoding="utf-8") as f:
            json.dump(coords, f)

        masks_ok = generate_blend_masks(frame_paths, coords, temp_masks, use_face_parsing=True)
        latents_ok = precompute_musetalk_latents(frame_paths, coords, temp_latents, fps=fps)

        swap_items = [
            (temp_frames, frames_dir, old_frames, True),
            (temp_coords, coords_path, old_coords, False),
        ]
        if masks_ok and os.path.isfile(temp_masks):
            swap_items.append((temp_masks, masks_path, old_masks, False))
        if latents_ok and os.path.isfile(temp_latents):
            swap_items.append((temp_latents, latents_path, old_latents, False))

        for _, target_p, backup_p, is_dir in swap_items:
            exists = os.path.isdir(target_p) if is_dir else os.path.isfile(target_p)
            if exists:
                os.replace(target_p, backup_p)
                backups.append((target_p, backup_p, is_dir))

        try:
            for temp_p, target_p, _, is_dir in swap_items:
                os.replace(temp_p, target_p)
                installed.append((target_p, is_dir))
        except Exception:
            for target_p, is_dir in reversed(installed):
                if is_dir and os.path.isdir(target_p):
                    shutil.rmtree(target_p, ignore_errors=True)
                elif not is_dir and os.path.isfile(target_p):
                    os.remove(target_p)
            for target_p, backup_p, is_dir in backups:
                exists = os.path.isdir(backup_p) if is_dir else os.path.isfile(backup_p)
                if exists and not os.path.exists(target_p):
                    os.replace(backup_p, target_p)
            raise

        for _, backup_p, is_dir in backups:
            if is_dir and os.path.isdir(backup_p):
                shutil.rmtree(backup_p, ignore_errors=True)
            elif not is_dir and os.path.isfile(backup_p):
                os.remove(backup_p)

        final_frames = [os.path.join(frames_dir, os.path.basename(p)) for p in frame_paths]
        update_preview_jpg(final_frames, os.path.join(avatar_dir, "preview.jpg"))

        ref_wav_path = os.path.join(avatar_dir, "ref.wav")
        ref_ok = False
        try:
            from utils.audio import extract_ref_wav_from_video

            ref_ok = extract_ref_wav_from_video(video_path, ref_wav_path, sample_rate=24000, min_sec=6.0, max_sec=12.0)
        except Exception as exc:
            print(f"Cảnh báo tách ref.wav cho '{avatar_id}': {exc}")

        print(
            f"Hoàn tất tạo avatar '{avatar_id}' (S3FD mượt, {fps} FPS): "
            f"{idx} khung hình -> {frames_dir} (masks={masks_ok}, latents={latents_ok}, ref.wav={ref_ok})"
        )

        return {
            "avatar_id": avatar_id,
            "frames": idx,
            "fps": int(fps),
            "frames_dir": frames_dir,
            "coords_path": coords_path,
            "blend_masks_path": masks_path if masks_ok else "",
            "latents_path": latents_path if latents_ok else "",
            "ref_wav": ref_wav_path if ref_ok or os.path.isfile(ref_wav_path) else "",
        }

    except Exception:
        for target_p, backup_p, is_dir in backups:
            exists = os.path.isdir(backup_p) if is_dir else os.path.isfile(backup_p)
            if exists and not os.path.exists(target_p):
                os.replace(backup_p, target_p)
        raise

    finally:
        if os.path.isdir(temp_frames):
            shutil.rmtree(temp_frames, ignore_errors=True)
        for tf in (temp_coords, temp_masks, temp_latents):
            if os.path.isfile(tf):
                os.remove(tf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo dữ liệu Avatar từ video nguồn (chuẩn S3FD mượt)")
    parser.add_argument("--video_path", default="data/avatars/mai/source.mp4")
    parser.add_argument("--avatar_id", default="mai")
    args = parser.parse_args()
    generate_avatar(args.video_path, args.avatar_id)
