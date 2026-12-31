import argparse
import json
import os
import shutil
import uuid

import cv2
import numpy as np

from utils.device import has_cuda


def _ema_two_way(arr: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """EMA chạy xuôi rồi chạy ngược: mượt như EMA nhưng KHÔNG làm khung trễ pha so với mặt."""
    fwd = np.asarray(arr, dtype=np.float32).copy()
    for i in range(1, len(fwd)):
        fwd[i] = alpha * fwd[i] + (1.0 - alpha) * fwd[i - 1]
    for i in range(len(fwd) - 2, -1, -1):
        fwd[i] = alpha * fwd[i] + (1.0 - alpha) * fwd[i + 1]
    return fwd


def _smooth_coords(coords: list[list[int]], window: int = 9) -> list[list[int]]:
    """Lọc trung vị 5 khung (bỏ khung nhận sai) rồi EMA hai chiều để khung mặt không rung và không trễ."""
    n = len(coords)
    if n < 3:
        return coords
    arr = np.asarray(coords, dtype=np.float32)
    half = 2 if window >= 5 else 1
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    med = np.stack([np.median(padded[i : i + 2 * half + 1], axis=0) for i in range(n)])
    return [[int(round(float(v))) for v in row] for row in _ema_two_way(med, alpha=0.5)]


def compute_face_rolls(frame_paths: list[str], stride: int = 1) -> list[float]:
    """
    Góc nghiêng đầu (độ) của từng khung, đo từ 2 mắt bằng models/scrfd_2.5g_kps.onnx.
    Wav2Lip chỉ đoán tốt khi mặt đứng thẳng nên lúc suy luận mặt sẽ được xoay thẳng theo góc này.
    """
    model_path = os.path.join("models", "scrfd_2.5g_kps.onnx")
    if not frame_paths or not os.path.isfile(model_path):
        return []
    from avatars.ultralight.face_detect_utils.detect_face import SCRFD

    det = SCRFD(model_path, confThreshold=0.1, nmsThreshold=0.5)
    keys, vals = [], []
    for i in range(0, len(frame_paths), max(1, stride)):
        img = cv2.imread(frame_paths[i])
        if img is None:
            continue
        _boxes, idxs, kps = det.detect(img)
        idxs = np.asarray(idxs).reshape(-1)
        if idxs.size == 0:
            continue
        eye_l, eye_r = kps[int(idxs[0])][0], kps[int(idxs[0])][1]
        ang = float(np.degrees(np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])))
        if abs(ang) <= 45.0:
            keys.append(i)
            vals.append(ang)
    if not keys:
        return []
    full = np.interp(np.arange(len(frame_paths)), keys, vals).astype(np.float32)
    return [round(float(v), 2) for v in _ema_two_way(full[:, None], alpha=0.5)[:, 0]]


def _try_load_s3fd():
    """Nạp bộ phát hiện mặt S3FD chuẩn huấn luyện của Wav2Lip nếu có models/s3fd.pth."""
    s3fd_path = os.path.join("models", "s3fd.pth")
    if not os.path.isfile(s3fd_path):
        return None
    try:
        import torch
        from avatars.wav2lip.face_detection.detection.sfd.net_s3fd import s3fd

        device = "cuda" if has_cuda() else "cpu"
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
    scale = min(1.0, 640.0 / float(max(fh, fw)))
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


def compute_smooth_coords_for_frames(frame_paths: list[str], s3fd_pack=None, stride: int = 2) -> list[list[int]]:
    """Tính coords.json mượt chuẩn S3FD (tự nội suy, lọc trung vị + EMA hai chiều, fallback Haar nếu thiếu S3FD)."""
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


def _extract_frames_at_fps(cap: cv2.VideoCapture, temp_frames: str, target_fps: int = 25) -> list[str]:
    """Tách khung hình chuẩn hóa đúng target_fps (mặc định 25fps) để đồng bộ tuyệt đối với bộ chia âm thanh."""
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1.0 or abs(src_fps - float(target_fps)) < 0.2:
        frame_paths = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_path = os.path.join(temp_frames, f"{idx:05d}.jpg")
            if not cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise IOError(f"Không ghi được khung hình: {frame_path}")
            frame_paths.append(frame_path)
            idx += 1
        return frame_paths

    # Lấy mẫu lại theo trục thời gian thực để chuẩn hóa 24fps/30fps/60fps -> đúng 25fps
    frame_paths = []
    src_idx = 0
    out_idx = 0
    next_t = 0.0
    dt = 1.0 / float(target_fps)
    last_frame = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cur_t = src_idx / src_fps
        last_frame = frame
        while cur_t + (0.5 / src_fps) >= next_t:
            frame_path = os.path.join(temp_frames, f"{out_idx:05d}.jpg")
            if not cv2.imwrite(frame_path, last_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise IOError(f"Không ghi được khung hình: {frame_path}")
            frame_paths.append(frame_path)
            out_idx += 1
            next_t = out_idx * dt
        src_idx += 1
    return frame_paths


def generate_avatar(video_path: str, avatar_id: str = "mai", target_fps: int = 25):
    """
    Tạo dữ liệu avatar từ video chuẩn 25 FPS:
    - frames/*.jpg (chuẩn hóa đúng 25fps, JPEG chất lượng 95)
    - coords.json (chuẩn S3FD + lọc mượt chống rung cằm/môi)
    - coords_wav2lip.json (cùng nội dung, tệp riêng của Wav2Lip; coords.json giữ cho công cụ cũ)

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
    temp_coords_w2l = os.path.join(avatar_dir, f".coords_build_{token}.w2l")

    frames_dir = os.path.join(avatar_dir, "frames")
    coords_path = os.path.join(avatar_dir, "coords.json")
    coords_w2l_path = os.path.join(avatar_dir, "coords_wav2lip.json")

    old_frames = os.path.join(avatar_dir, f".frames_previous_{token}")
    old_coords = os.path.join(avatar_dir, f".coords_previous_{token}")
    old_coords_w2l = os.path.join(avatar_dir, f".coords_previous_{token}.w2l")

    cap = None
    frames_backed_up = False
    coords_backed_up = False
    coords_w2l_backed_up = False
    new_frames_installed = False
    new_coords_installed = False

    try:
        os.makedirs(temp_frames)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {video_path}")

        frame_paths = _extract_frames_at_fps(cap, temp_frames, target_fps=max(10, int(target_fps)))
        idx = len(frame_paths)

        cap.release()
        cap = None

        if idx == 0:
            raise ValueError("Video không có khung hình hợp lệ.")

        coords = compute_smooth_coords_for_frames(frame_paths, stride=2)
        rolls = compute_face_rolls(frame_paths)

        with open(temp_coords, "w", encoding="utf-8") as f:
            json.dump(coords, f)
        with open(temp_coords_w2l, "w", encoding="utf-8") as f:
            json.dump(coords, f)

        if os.path.isdir(frames_dir):
            os.replace(frames_dir, old_frames)
            frames_backed_up = True

        if os.path.isfile(coords_path):
            os.replace(coords_path, old_coords)
            coords_backed_up = True

        if os.path.isfile(coords_w2l_path):
            os.replace(coords_w2l_path, old_coords_w2l)
            coords_w2l_backed_up = True

        try:
            os.replace(temp_frames, frames_dir)
            new_frames_installed = True
            os.replace(temp_coords, coords_path)
            new_coords_installed = True
            os.replace(temp_coords_w2l, coords_w2l_path)
        except Exception:
            if new_frames_installed and os.path.isdir(frames_dir):
                shutil.rmtree(frames_dir)
            if frames_backed_up and os.path.isdir(old_frames):
                os.replace(old_frames, frames_dir)
            if new_coords_installed and os.path.isfile(coords_path):
                os.remove(coords_path)
            if coords_backed_up and os.path.isfile(old_coords):
                os.replace(old_coords, coords_path)
            if coords_w2l_backed_up and os.path.isfile(old_coords_w2l):
                os.replace(old_coords_w2l, coords_w2l_path)
            raise

        with open(os.path.join(avatar_dir, "face_roll.json"), "w", encoding="utf-8") as f:
            json.dump(rolls, f)
        # Mặt nạ môi tính theo khung hình/coords cũ không còn khớp -> tính lại cho đúng video mới
        old_masks = os.path.join(avatar_dir, "mouth_masks.npz")
        if os.path.isfile(old_masks):
            os.remove(old_masks)
        try:
            from avatars.wav2lip.mouth_masks import build_mouth_masks

            build_mouth_masks(avatar_dir)
        except Exception as exc:
            print(f"Chưa tạo được mouth_masks.npz ({exc}) -> dùng mặt nạ elip mềm.")

        if os.path.isdir(old_frames):
            shutil.rmtree(old_frames)
        # Giữ coords.json trước đó làm bản sao lưu (không ghi đè bản .bak cũ hơn)
        if os.path.isfile(old_coords):
            bak = os.path.join(avatar_dir, "coords.json.bak")
            if os.path.exists(bak):
                os.remove(old_coords)
            else:
                os.replace(old_coords, bak)
        if os.path.isfile(old_coords_w2l):
            os.remove(old_coords_w2l)

        print(f"Hoàn tất tạo avatar '{avatar_id}' (S3FD mượt @ {target_fps}fps): {idx} khung hình -> {frames_dir}")

        return {
            "avatar_id": avatar_id,
            "frames": idx,
            "fps": target_fps,
            "frames_dir": frames_dir,
            "coords_path": coords_path,
            "coords_wav2lip_path": coords_w2l_path,
        }

    except Exception:
        if frames_backed_up and not os.path.exists(frames_dir):
            if os.path.isdir(old_frames):
                os.replace(old_frames, frames_dir)
        if coords_backed_up and not os.path.exists(coords_path):
            if os.path.isfile(old_coords):
                os.replace(old_coords, coords_path)
        if coords_w2l_backed_up and not os.path.exists(coords_w2l_path):
            if os.path.isfile(old_coords_w2l):
                os.replace(old_coords_w2l, coords_w2l_path)
        raise

    finally:
        if cap is not None:
            cap.release()
        if os.path.isdir(temp_frames):
            shutil.rmtree(temp_frames, ignore_errors=True)
        if os.path.isfile(temp_coords):
            os.remove(temp_coords)
        if os.path.isfile(temp_coords_w2l):
            os.remove(temp_coords_w2l)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo dữ liệu Avatar từ video nguồn (chuẩn S3FD mượt)")
    parser.add_argument("--video_path", default="data/avatars/mai/source.mp4")
    parser.add_argument("--avatar_id", default="mai")
    args = parser.parse_args()
    generate_avatar(args.video_path, args.avatar_id)
