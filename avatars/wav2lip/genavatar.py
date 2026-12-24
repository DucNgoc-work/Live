import argparse
import json
import os
import shutil
import uuid

import cv2


def generate_avatar(video_path: str, avatar_id: str = "mai"):
    """
    Tạo dữ liệu avatar từ video:
    - frames/*.jpg
    - coords.json

    Dữ liệu cũ chỉ được thay thế sau khi xử lý video thành công.
    """

    # Kiểm tra Avatar ID để tránh ghi file ra ngoài thư mục avatar.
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

    frames_dir = os.path.join(avatar_dir, "frames")
    coords_path = os.path.join(avatar_dir, "coords.json")

    old_frames = os.path.join(avatar_dir, f".frames_previous_{token}")
    old_coords = os.path.join(avatar_dir, f".coords_previous_{token}")

    cap = None
    frames_backed_up = False
    coords_backed_up = False
    new_frames_installed = False
    new_coords_installed = False

    try:
        os.makedirs(temp_frames)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {video_path}")

        cascade = None

        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            xml_path = (
                cv2.data.haarcascades
                + "haarcascade_frontalface_default.xml"
            )

            if os.path.isfile(xml_path):
                candidate = cv2.CascadeClassifier(xml_path)

                if not candidate.empty():
                    cascade = candidate

        coords = []
        last_box = None
        idx = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_path = os.path.join(
                temp_frames,
                f"{idx:05d}.jpg"
            )

            if not cv2.imwrite(frame_path, frame):
                raise IOError(f"Không ghi được khung hình: {frame_path}")

            if cascade is not None:
                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = cascade.detectMultiScale(
                    gray,
                    1.2,
                    5,
                    minSize=(80, 80)
                )

                if len(faces) > 0:
                    x, y, w, h = max(
                        faces,
                        key=lambda b: b[2] * b[3]
                    )

                    last_box = [
                        int(x),
                        int(y),
                        int(w),
                        int(h)
                    ]

            if last_box is None:
                fh, fw = frame.shape[:2]

                last_box = [
                    int(fw * 0.25),
                    int(fh * 0.15),
                    int(fw * 0.5),
                    int(fh * 0.55)
                ]

            coords.append(last_box)
            idx += 1

        cap.release()
        cap = None

        if idx == 0:
            raise ValueError("Video không có khung hình hợp lệ.")

        # Ghi tọa độ vào file tạm trước khi thay dữ liệu cũ.
        with open(temp_coords, "w", encoding="utf-8") as f:
            json.dump(coords, f)

        # Sao lưu dữ liệu cũ nếu tồn tại.
        if os.path.isdir(frames_dir):
            os.replace(frames_dir, old_frames)
            frames_backed_up = True

        if os.path.isfile(coords_path):
            os.replace(coords_path, old_coords)
            coords_backed_up = True

        try:
            os.replace(temp_frames, frames_dir)
            new_frames_installed = True

            os.replace(temp_coords, coords_path)
            new_coords_installed = True

        except Exception:
            # Khôi phục dữ liệu cũ nếu thay thế không thành công.
            if new_frames_installed and os.path.isdir(frames_dir):
                shutil.rmtree(frames_dir)

            if frames_backed_up and os.path.isdir(old_frames):
                os.replace(old_frames, frames_dir)

            if new_coords_installed and os.path.isfile(coords_path):
                os.remove(coords_path)

            if coords_backed_up and os.path.isfile(old_coords):
                os.replace(old_coords, coords_path)

            raise

        # Chỉ dọn bản sao cũ sau khi dữ liệu mới đã được cài đặt.
        if os.path.isdir(old_frames):
            shutil.rmtree(old_frames)

        if os.path.isfile(old_coords):
            os.remove(old_coords)

        print(
            f"Hoàn tất tạo avatar '{avatar_id}': "
            f"{idx} khung hình -> {frames_dir}"
        )

        return {
            "avatar_id": avatar_id,
            "frames": idx,
            "frames_dir": frames_dir,
            "coords_path": coords_path
        }

    except Exception:
        # Nếu lỗi xảy ra trước giai đoạn thay dữ liệu,
        # dữ liệu cũ vẫn được giữ nguyên.
        if frames_backed_up and not os.path.exists(frames_dir):
            if os.path.isdir(old_frames):
                os.replace(old_frames, frames_dir)

        if coords_backed_up and not os.path.exists(coords_path):
            if os.path.isfile(old_coords):
                os.replace(old_coords, coords_path)

        raise

    finally:
        if cap is not None:
            cap.release()

        if os.path.isdir(temp_frames):
            shutil.rmtree(temp_frames, ignore_errors=True)

        if os.path.isfile(temp_coords):
            os.remove(temp_coords)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tạo dữ liệu Avatar từ video nguồn"
    )

    parser.add_argument(
        "--video_path",
        default="data/avatars/mai/source.mp4"
    )

    parser.add_argument(
        "--avatar_id",
        default="mai"
    )

    args = parser.parse_args()

    generate_avatar(
        args.video_path,
        args.avatar_id
    )
