"""Xuất khung hình trạng thái im lặng cho nhân vật.

Lúc im lặng chỉ dùng khung hình gốc. Không chạy Wav2Lip ở đây: ảnh 96x96 của model phóng to
sẽ làm mờ vùng miệng dù không có câu nào để nhép.
"""
import argparse
from pathlib import Path

import cv2


def generate_silence_frames(avatar_dir: Path) -> int:
    avatar_dir = Path(avatar_dir).resolve()
    src_dir = avatar_dir / "frames"
    paths = sorted([*src_dir.glob("*.jpg"), *src_dir.glob("*.png")]) if src_dir.is_dir() else []
    out_dir = avatar_dir / "silence_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    if paths:
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                cv2.imwrite(str(out_dir / f"{count:06d}.png"), img)
                count += 1
    else:
        cap = cv2.VideoCapture(str(avatar_dir / "source.mp4"))
        while True:
            ok, img = cap.read()
            if not ok:
                break
            cv2.imwrite(str(out_dir / f"{count:06d}.png"), img)
            count += 1
        cap.release()
    if count == 0:
        raise RuntimeError(f"Không đọc được khung hình từ {src_dir} hoặc {avatar_dir / 'source.mp4'}")
    print(f"Đã xuất {count} khung hình gốc vào {out_dir}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xuất khung hình im lặng (ảnh gốc) cho nhân vật.")
    parser.add_argument("--avatar_dir", type=Path, required=True, help="VD: data/avatars/minhthu")
    generate_silence_frames(parser.parse_args().avatar_dir)
