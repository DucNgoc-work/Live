import os
import cv2
import numpy as np
from avatars.base_avatar import BaseAvatar
from avatars.wav2lip.models.wav2lip import load_wav2lip_checkpoint
from utils.logger import get_logger

logger = get_logger("Wav2LipAvatar")


class Wav2LipAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "ngoclinh", video_path: str | None = None, fps: int = 25):
        self.avatar_id = avatar_id
        self.fps = fps
        self.video_path = video_path or os.path.join("data", "avatars", avatar_id, "source.mp4")
        self.checkpoint_path = os.path.join("models", "wav2lip.pth")
        self.model = load_wav2lip_checkpoint(self.checkpoint_path, device="cpu")
        self.frames: list[np.ndarray] = []
        self.idx = 0
        self._load_frames()

    def _load_frames(self):
        if not os.path.exists(self.video_path):
            logger.warning(f"Không tìm thấy video {self.video_path} -> tạo khung hình nền dự phòng.")
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                blank,
                f"Avatar: {self.avatar_id} (thieu source.mp4)",
                (60, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            self.frames = [blank]
            return

        cap = cv2.VideoCapture(self.video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if frames:
            self.frames = frames
            logger.info(f"Đã nạp {len(self.frames)} khung hình từ {self.video_path}")
        else:
            logger.warning(f"Video {self.video_path} rỗng -> dùng khung hình nền dự phòng.")
            self.frames = [np.zeros((480, 640, 3), dtype=np.uint8)]

    def next_frame(self) -> np.ndarray:
        frame = self.frames[self.idx % len(self.frames)]
        self.idx += 1
        return frame
