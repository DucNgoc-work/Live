import argparse
import json
import os
import pickle
import shutil
import uuid

import cv2
import numpy as np


def _smooth_boxes_xywh(boxes: list[list[int]], fw: int, fh: int, window: int = 7) -> list[list[int]]:
    """Lọc mượt Gaussian tọa độ landmark giữa các khung hình để tránh rung/lệch 1-2px khi dán ngược."""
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


def _detect_face_box(frame, frame_path: str, landmark, cascade, last_ul_box, last_full_box=None):
    """
    Trả về tuple (ultralight_box_xywh, full_face_box_xywh):
    - ultralight_box_xywh: khung vuông từ chóp mũi (lms[52]) xuống cằm -> lưu coords.pkl & cắt face_imgs/*.jpg.
    - full_face_box_xywh: khung trọn khuôn mặt từ trán/chân mày xuống cằm -> lưu coords.json cho Wav2Lip/MuseTalk.
    """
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

                fx1 = int(np.min(lms[:, 0]) + x1)
                fx2 = int(np.max(lms[:, 0]) + x1)
                fy2 = int(np.max(lms[:, 1]) + y1)
                brow_top = int(np.min(lms[:, 1]) + y1)
                fy1 = max(0, brow_top - int(round(0.18 * max(1, fy2 - brow_top))))
                full_box = _clamp_box(fx1, fy1, max(24, fx2 - fx1), max(24, fy2 - fy1), fw, fh)

                if width > 24:
                    ul_box = _clamp_box(xmin, ymin, width, width, fw, fh)
                    return ul_box, full_box
        except Exception:
            pass

    if cascade is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            full_box = _clamp_box(int(x), int(y), int(w), int(h), fw, fh)
            size = max(int(w), int(h))
            cx = int(x + w // 2)
            cy = int(y + h // 2)
            ul_box = _clamp_box(cx - size // 2, cy - size // 2, size, size, fw, fh)
            return ul_box, full_box

    if last_ul_box is not None:
        return list(last_ul_box), list(last_full_box if last_full_box is not None else last_ul_box)

    fallback = _clamp_box(int(fw * 0.25), int(fh * 0.15), int(fw * 0.5), int(fh * 0.55), fw, fh)
    return fallback, list(fallback)


def generate_avatar(
    video_path: str,
    avatar_id: str = "ultralight_avatar1",
    img_size: int = 168,
    checkpoint: str = "",
    target_fps: int = 25,
):
    """
    Tạo dữ liệu avatar cho mô hình Ultralight chuẩn 25 FPS từ video nguồn:
    - frames/*.jpg (khung hình gốc chuẩn hóa đúng 25fps)
    - face_imgs/*.jpg (khung mặt cắt vuông 1:1 theo landmark chuẩn Ultralight, mặc định 168x168)
    - coords_ultralight.json (khung vuông mũi-cằm [x, y, w, h])
    - coords.pkl (tọa độ (xmin, ymin, xmax, ymax) tương thích chuẩn Ultralight)
    - ultralight/ultralight.pth (nếu cung cấp đường dẫn checkpoint)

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

    frames_dir = os.path.join(avatar_dir, "frames")
    face_imgs_dir = os.path.join(avatar_dir, "face_imgs")
    coords_json_path = os.path.join(avatar_dir, "coords_ultralight.json")
    legacy_full_json = os.path.join(avatar_dir, "coords.json")
    coords_pkl_path = os.path.join(avatar_dir, "coords.pkl")

    old_frames = os.path.join(avatar_dir, f".frames_previous_{token}")
    old_faces = os.path.join(avatar_dir, f".face_imgs_previous_{token}")
    old_coords_json = os.path.join(avatar_dir, f".coords_previous_{token}.json")
    old_coords_pkl = os.path.join(avatar_dir, f".coords_previous_{token}.pkl")

    cap = None
    backups = []
    installed = []

    try:
        os.makedirs(temp_frames)
        os.makedirs(temp_faces)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {video_path}")

        landmark = _try_init_landmark()
        cascade = _try_init_haar()

        ul_boxes_xywh = []
        full_boxes_xywh = []
        coords_xyxy = []
        frame_sizes = None
        last_ul_box = None
        last_full_box = None
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        resample_25 = src_fps > 1.0 and abs(src_fps - float(target_fps)) >= 0.2
        dt = 1.0 / float(max(10, int(target_fps)))
        src_idx = 0
        idx = 0
        next_t = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_sizes = (frame.shape[1], frame.shape[0])
            if resample_25:
                cur_t = src_idx / src_fps
                src_idx += 1
                if cur_t + (0.5 / src_fps) < next_t:
                    continue
                while cur_t + (0.5 / src_fps) >= next_t:
                    frame_path = os.path.join(temp_frames, f"{idx:05d}.jpg")
                    if not cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                        raise IOError(f"Không ghi được khung hình: {frame_path}")
                    ul_box, full_box = _detect_face_box(frame, frame_path, landmark, cascade, last_ul_box, last_full_box)
                    last_ul_box, last_full_box = ul_box, full_box
                    ul_boxes_xywh.append(ul_box)
                    full_boxes_xywh.append(full_box)
                    idx += 1
                    next_t = idx * dt
            else:
                frame_path = os.path.join(temp_frames, f"{idx:05d}.jpg")
                if not cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise IOError(f"Không ghi được khung hình: {frame_path}")
                ul_box, full_box = _detect_face_box(frame, frame_path, landmark, cascade, last_ul_box, last_full_box)
                last_ul_box, last_full_box = ul_box, full_box
                ul_boxes_xywh.append(ul_box)
                full_boxes_xywh.append(full_box)
                idx += 1

        cap.release()
        cap = None

        if idx == 0:
            raise ValueError("Video không có khung hình hợp lệ.")

        # Lọc mượt cả 2 hệ tọa độ riêng biệt: Ultralight (coords.pkl) & Full-face (coords.json)
        if frame_sizes is not None:
            ul_boxes_xywh = _smooth_boxes_xywh(ul_boxes_xywh, frame_sizes[0], frame_sizes[1], window=7)
            full_boxes_xywh = _smooth_boxes_xywh(full_boxes_xywh, frame_sizes[0], frame_sizes[1], window=7)

        for f_idx, (x, y, w, h) in enumerate(ul_boxes_xywh):
            frame_path = os.path.join(temp_frames, f"{f_idx:05d}.jpg")
            frame = cv2.imread(frame_path)
            crop_img = frame[y : y + h, x : x + w] if frame is not None else None
            if crop_img is None or crop_img.size == 0:
                crop_img = frame
            face_resized = cv2.resize(
                crop_img,
                (target_size, target_size),
                interpolation=cv2.INTER_AREA,
            )
            face_path = os.path.join(temp_faces, f"{f_idx:05d}.jpg")
            if not cv2.imwrite(face_path, face_resized):
                raise IOError(f"Không ghi được ảnh khuôn mặt: {face_path}")
            coords_xyxy.append((x, y, x + w, y + h))

        with open(temp_coords_json, "w", encoding="utf-8") as f:
            json.dump(ul_boxes_xywh, f)

        with open(temp_coords_pkl, "wb") as f:
            pickle.dump(coords_xyxy, f)

        swap_items = [
            (temp_frames, frames_dir, old_frames, True),
            (temp_faces, face_imgs_dir, old_faces, True),
            (temp_coords_json, coords_json_path, old_coords_json, False),
            (temp_coords_pkl, coords_pkl_path, old_coords_pkl, False),
        ]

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

        # Khung cả mặt chỉ ghi khi nhân vật chưa có tọa độ Wav2Lip, không đè lên bản S3FD đã dựng
        if not os.path.isfile(legacy_full_json) and not os.path.isfile(os.path.join(avatar_dir, "coords_wav2lip.json")):
            with open(legacy_full_json, "w", encoding="utf-8") as f:
                json.dump(full_boxes_xywh, f)

        if checkpoint and os.path.isfile(checkpoint):
            pth_path = os.path.join(avatar_dir, "ultralight", "ultralight.pth")
            os.makedirs(os.path.dirname(pth_path), exist_ok=True)
            shutil.copy2(checkpoint, pth_path)

        print(
            f"Hoàn tất tạo avatar Ultralight '{avatar_id}': "
            f"{idx} khung hình -> {frames_dir}"
        )

        return {
            "avatar_id": avatar_id,
            "model": "ultralight",
            "frames": idx,
            "frames_dir": frames_dir,
            "face_imgs_dir": face_imgs_dir,
            "coords_path": coords_json_path,
            "coords_pkl_path": coords_pkl_path,
            "img_size": target_size,
        }

    except Exception:
        for target_path, backup_path, is_dir in backups:
            exists = os.path.isdir(backup_path) if is_dir else os.path.isfile(backup_path)
            if exists and not os.path.exists(target_path):
                os.replace(backup_path, target_path)
        raise

    finally:
        if cap is not None:
            cap.release()
        for temp_dir in (temp_frames, temp_faces):
            if os.path.isdir(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
        for temp_file in (temp_coords_json, temp_coords_pkl):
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
