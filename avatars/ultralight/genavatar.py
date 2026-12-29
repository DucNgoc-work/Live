import argparse
import json
import os
import pickle
import shutil
import uuid

import cv2


def _valid_avatar_id(avatar_id: str) -> bool:
    return bool(
        avatar_id
        and avatar_id not in (".", "..")
        and all(
            ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for ch in avatar_id
        )
    )


def _try_init_landmark():
    """Khởi tạo bộ phát hiện landmark Ultralight nếu đủ trọng số ONNX/PFLD."""
    required = [
        os.path.join("avatars", "ultralight", "face_detect_utils", "mean_face.txt"),
        os.path.join("models", "scrfd_2.5g_kps.onnx"),
        os.path.join("models", "checkpoint_epoch_335.pth.tar"),
    ]
    if not all(os.path.isfile(p) for p in required):
        return None
    try:
        from avatars.ultralight.face_detect_utils.get_landmark import Landmark

        return Landmark()
    except Exception:
        return None


def _try_init_haar():
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.isfile(xml_path):
            candidate = cv2.CascadeClassifier(xml_path)
            if not candidate.empty():
                return candidate
    return None


def _clamp_box(x: int, y: int, w: int, h: int, fw: int, fh: int) -> list[int]:
    x1 = max(0, min(int(x), fw - 2))
    y1 = max(0, min(int(y), fh - 2))
    x2 = max(x1 + 2, min(int(x + w), fw))
    y2 = max(y1 + 2, min(int(y + h), fh))
    return [x1, y1, x2 - x1, y2 - y1]


def _detect_face_box(frame, frame_path: str, landmark, cascade, last_box):
    fh, fw = frame.shape[:2]

    if landmark is not None:
        try:
            if hasattr(landmark, "detect_frame"):
                lms, x1, y1 = landmark.detect_frame(frame)
            else:
                lms, x1, y1 = landmark.detect(frame_path)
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
            size = max(int(w), int(h))
            cx = int(x + w // 2)
            cy = int(y + h // 2)
            return _clamp_box(cx - size // 2, cy - size // 2, size, size, fw, fh)

    if last_box is not None:
        return list(last_box)

    return _clamp_box(int(fw * 0.25), int(fh * 0.15), int(fw * 0.5), int(fh * 0.55), fw, fh)


def generate_avatar(
    video_path: str,
    avatar_id: str = "ultralight_avatar1",
    img_size: int = 168,
    checkpoint: str = "",
    fps: int = 25,
):
    """
    Tạo dữ liệu avatar cho mô hình Ultralight chuẩn 25 FPS từ video nguồn:
    - frames/*.jpg (khung hình gốc sạch chuẩn 25 FPS)
    - face_imgs/*.jpg (khung mặt cắt chuẩn Ultralight, mặc định 168x168)
    - coords.json (tọa độ [x, y, w, h] cho BaseAvatar/UltralightAvatar)
    - coords.pkl (tọa độ (xmin, ymin, xmax, ymax) tương thích chuẩn Ultralight)
    - blend_masks.npz (mặt nạ hòa trộn mượt vùng miệng/cằm)
    - latents.pt (FP16 MuseTalk VAE latents nếu có models/sd-vae-ft-mse)
    - ultralight.pth (nếu cung cấp đường dẫn checkpoint)
    - ref.wav (giọng gốc sạch mono 24kHz, 6-12s)

    Dữ liệu cũ chỉ được thay thế sau khi xử lý video thành công.
    """
    if not _valid_avatar_id(avatar_id):
        raise ValueError("Avatar ID không hợp lệ.")

    avatar_dir = os.path.join("data", "avatars", avatar_id)
    video_path = os.path.abspath(video_path)

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    target_size = int(img_size) if img_size and int(img_size) >= 168 else 168
    os.makedirs(avatar_dir, exist_ok=True)

    token = uuid.uuid4().hex
    temp_frames = os.path.join(avatar_dir, f".frames_build_{token}")
    temp_faces = os.path.join(avatar_dir, f".face_imgs_build_{token}")
    temp_coords_json = os.path.join(avatar_dir, f".coords_build_{token}.json")
    temp_coords_pkl = os.path.join(avatar_dir, f".coords_build_{token}.pkl")
    temp_masks = os.path.join(avatar_dir, f".masks_build_{token}.npz")
    temp_latents = os.path.join(avatar_dir, f".latents_build_{token}.pt")

    frames_dir = os.path.join(avatar_dir, "frames")
    face_imgs_dir = os.path.join(avatar_dir, "face_imgs")
    coords_json_path = os.path.join(avatar_dir, "coords.json")
    coords_pkl_path = os.path.join(avatar_dir, "coords.pkl")
    masks_path = os.path.join(avatar_dir, "blend_masks.npz")
    latents_path = os.path.join(avatar_dir, "latents.pt")

    old_frames = os.path.join(avatar_dir, f".frames_previous_{token}")
    old_faces = os.path.join(avatar_dir, f".face_imgs_previous_{token}")
    old_coords_json = os.path.join(avatar_dir, f".coords_previous_{token}.json")
    old_coords_pkl = os.path.join(avatar_dir, f".coords_previous_{token}.pkl")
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
        if not frame_paths:
            raise ValueError("Video không có khung hình hợp lệ.")

        os.makedirs(temp_faces, exist_ok=True)
        landmark = _try_init_landmark()
        cascade = _try_init_haar()

        coords_xywh = []
        coords_xyxy = []
        last_box = None
        for idx, frame_path in enumerate(frame_paths):
            frame = cv2.imread(frame_path)
            if frame is None:
                raise IOError(f"Không đọc được khung hình: {frame_path}")

            box = _detect_face_box(frame, frame_path, landmark, cascade, last_box)
            last_box = box
            x, y, w, h = box

            crop_img = frame[y : y + h, x : x + w]
            if crop_img.size == 0:
                crop_img = frame
            face_resized = cv2.resize(
                crop_img,
                (target_size, target_size),
                interpolation=cv2.INTER_AREA,
            )
            face_path = os.path.join(temp_faces, f"{idx:05d}.jpg")
            if not cv2.imwrite(face_path, face_resized):
                raise IOError(f"Không ghi được ảnh khuôn mặt: {face_path}")

            coords_xywh.append([x, y, w, h])
            coords_xyxy.append((x, y, x + w, y + h))

        idx = len(frame_paths)

        with open(temp_coords_json, "w", encoding="utf-8") as f:
            json.dump(coords_xywh, f)

        with open(temp_coords_pkl, "wb") as f:
            pickle.dump(coords_xyxy, f)

        masks_ok = generate_blend_masks(frame_paths, coords_xywh, temp_masks, use_face_parsing=True)
        latents_ok = precompute_musetalk_latents(frame_paths, coords_xywh, temp_latents, fps=fps)

        swap_items = [
            (temp_frames, frames_dir, old_frames, True),
            (temp_faces, face_imgs_dir, old_faces, True),
            (temp_coords_json, coords_json_path, old_coords_json, False),
            (temp_coords_pkl, coords_pkl_path, old_coords_pkl, False),
        ]
        if masks_ok and os.path.isfile(temp_masks):
            swap_items.append((temp_masks, masks_path, old_masks, False))
        if latents_ok and os.path.isfile(temp_latents):
            swap_items.append((temp_latents, latents_path, old_latents, False))

        for _, target_path, backup_path, is_dir in swap_items:
            exists = os.path.isdir(target_path) if is_dir else os.path.isfile(target_path)
            if exists:
                os.replace(target_path, backup_path)
                backups.append((target_path, backup_path, is_dir))

        try:
            for temp_path, target_path, _, is_dir in swap_items:
                os.replace(temp_path, target_path)
                installed.append((target_path, is_dir))
        except Exception:
            for target_path, is_dir in reversed(installed):
                if is_dir and os.path.isdir(target_path):
                    shutil.rmtree(target_path, ignore_errors=True)
                elif not is_dir and os.path.isfile(target_path):
                    os.remove(target_path)
            for target_path, backup_path, is_dir in backups:
                exists = os.path.isdir(backup_path) if is_dir else os.path.isfile(backup_path)
                if exists and not os.path.exists(target_path):
                    os.replace(backup_path, target_path)
            raise

        for _, backup_path, is_dir in backups:
            if is_dir and os.path.isdir(backup_path):
                shutil.rmtree(backup_path, ignore_errors=True)
            elif not is_dir and os.path.isfile(backup_path):
                os.remove(backup_path)

        final_frames = [os.path.join(frames_dir, os.path.basename(p)) for p in frame_paths]
        update_preview_jpg(final_frames, os.path.join(avatar_dir, "preview.jpg"))

        if checkpoint and os.path.isfile(checkpoint):
            pth_path = os.path.join(avatar_dir, "ultralight.pth")
            shutil.copy2(checkpoint, pth_path)

        ref_wav_path = os.path.join(avatar_dir, "ref.wav")
        ref_ok = False
        try:
            from utils.audio import extract_ref_wav_from_video

            ref_ok = extract_ref_wav_from_video(video_path, ref_wav_path, sample_rate=24000, min_sec=6.0, max_sec=12.0)
        except Exception as exc:
            print(f"Cảnh báo tách ref.wav cho '{avatar_id}': {exc}")

        print(
            f"Hoàn tất tạo avatar Ultralight '{avatar_id}' ({fps} FPS): "
            f"{idx} khung hình -> {frames_dir} (masks={masks_ok}, latents={latents_ok}, ref.wav={ref_ok})"
        )

        return {
            "avatar_id": avatar_id,
            "model": "ultralight",
            "fps": int(fps),
            "frames": idx,
            "frames_dir": frames_dir,
            "face_imgs_dir": face_imgs_dir,
            "coords_path": coords_json_path,
            "coords_pkl_path": coords_pkl_path,
            "blend_masks_path": masks_path if masks_ok else "",
            "latents_path": latents_path if latents_ok else "",
            "img_size": target_size,
            "ref_wav": ref_wav_path if ref_ok or os.path.isfile(ref_wav_path) else "",
        }

    except Exception:
        for target_path, backup_path, is_dir in backups:
            exists = os.path.isdir(backup_path) if is_dir else os.path.isfile(backup_path)
            if exists and not os.path.exists(target_path):
                os.replace(backup_path, target_path)
        raise

    finally:
        for temp_dir in (temp_frames, temp_faces):
            if os.path.isdir(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
        for temp_file in (temp_coords_json, temp_coords_pkl, temp_masks, temp_latents):
            if os.path.isfile(temp_file):
                os.remove(temp_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tạo dữ liệu Avatar Ultralight từ video nguồn",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video_path", default="", type=str)
    parser.add_argument("--img_size", default=168, type=int)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--avatar_id", default="ultralight_avatar1", type=str)
    args = parser.parse_args()

    generate_avatar(
        video_path=args.video_path,
        avatar_id=args.avatar_id,
        img_size=args.img_size,
        checkpoint=args.checkpoint,
    )
