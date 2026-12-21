import argparse
import json
import os
import cv2

def generate_avatar(video_path: str, avatar_id: str = "mai"):
    avatar_dir = os.path.join("data", "avatars", avatar_id)
    frames_dir = os.path.join(avatar_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video tại: {video_path}")

    cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.exists(xml_path):
            cascade = cv2.CascadeClassifier(xml_path)

    coords = []
    last_box = None
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(os.path.join(frames_dir, f"{idx:05d}.jpg"), frame)

        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                last_box = [int(x), int(y), int(w), int(h)]

        if last_box is None:
            fh, fw = frame.shape[:2]
            last_box = [int(fw * 0.25), int(fh * 0.15), int(fw * 0.5), int(fh * 0.55)]

        coords.append(last_box)
        idx += 1

    cap.release()

    coords_path = os.path.join(avatar_dir, "coords.json")
    with open(coords_path, "w", encoding="utf-8") as f:
        json.dump(coords, f)

    print(f"Hoàn tất tạo avatar '{avatar_id}': {idx} khung hình -> {frames_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo dữ liệu Avatar từ video nguồn")
    parser.add_argument("--video_path", default="data/avatars/mai/source.mp4")
    parser.add_argument("--avatar_id", default="mai")
    args = parser.parse_args()
    generate_avatar(args.video_path, args.avatar_id)
