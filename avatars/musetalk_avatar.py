import os
import cv2
import numpy as np
from avatars.base_avatar import BaseAvatar
from registry import AVATAR_REGISTRY
from utils.device import get_device
from utils.logger import get_logger

logger = get_logger("MuseTalkAvatar")


@AVATAR_REGISTRY.register("musetalk")
class MuseTalkAvatar(BaseAvatar):
    """Mô hình nhép môi MuseTalk (kế thừa BaseAvatar)."""

    def __init__(self, avatar_id: str = "phuongloan", fps: int = 25, img_size: int = 256):
        super().__init__(avatar_id=avatar_id, model_name="musetalk", fps=fps, img_size=img_size)
        self.device = get_device()
        self.cap = None
        self.model = None
        self.load_model()

    def load_model(self):
        weights_path = os.path.join("models", "musetalk.pth")
        if os.path.exists(weights_path):
            logger.info(f"Đã tìm thấy trọng số MuseTalk tại {weights_path} (device={self.device})")
            # Khi có đủ weight & pipeline MuseTalk, nạp model tại đây.
        else:
            logger.warning("Chưa có models/musetalk.pth -> chạy chế độ phát video nguồn lặp lại.")
        if self.has_source_video():
            self.cap = cv2.VideoCapture(self.source_video)

    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            if ret:
                return frame
        return np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
