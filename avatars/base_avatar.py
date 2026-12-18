from abc import ABC, abstractmethod
import glob
import os
import cv2
import numpy as np
from utils.device import get_device
from utils.logger import get_logger

logger = get_logger("BaseAvatar")

class BaseAvatar(ABC):
    def __init__(self, avatar_id: str, video_path: str):
        self.avatar_id = avatar_id
        self.video_path = video_path
        self.device = get_device()
        self.avatar_dir = os.path.join("data", "avatars", avatar_id)
        self.frames_dir = os.path.join(self.avatar_dir, "frames")
        self.frames = self._load_frames()
        self.index = 0
        self.direction = 1

    def _load_frames(self) -> list:
        # Ưu tiên đọc khung hình đã tiền xử lý trong data/avatars/<id>/frames/
        img_paths = sorted(glob.glob(os.path.join(self.frames_dir, "*.jpg")))
        if img_paths:
            frames = [cv2.imread(p) for p in img_paths]
            frames = [f for f in frames if f is not None]
            if frames:
                logger.info(f"Đã nạp {len(frames)} khung hình từ {self.frames_dir}")
                return frames

        # Dự phòng: đọc trực tiếp từ file video source.mp4
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu avatar tại '{self.frames_dir}' hoặc '{self.video_path}'."
            )
        cap = cv2.VideoCapture(self.video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            raise ValueError(f"Video '{self.video_path}' không có khung hình hợp lệ.")
        logger.info(f"Đã nạp {len(frames)} khung hình từ {self.video_path}")
        return frames

    def next_base_frame(self) -> tuple[int, np.ndarray]:
        idx = self.index
        frame = self.frames[idx].copy()
        if len(self.frames) > 1:
            self.index += self.direction
            if self.index >= len(self.frames) - 1:
                self.index = len(self.frames) - 1
                self.direction = -1
            elif self.index <= 0:
                self.index = 0
                self.direction = 1
        return idx, frame

    @abstractmethod
    def render_frame(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Nhận đoạn âm thanh PCM 20ms và trả về khung hình BGR đã đồng bộ."""
        pass
