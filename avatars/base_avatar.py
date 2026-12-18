import os
from abc import ABC, abstractmethod
import numpy as np


class BaseAvatar(ABC):
    """Lớp cơ sở chung cho các mô hình nhép môi (wav2lip, musetalk, ultralight)."""

    def __init__(self, avatar_id: str, model_name: str = "wav2lip", fps: int = 25, img_size: int = 256):
        self.avatar_id = avatar_id
        self.model_name = model_name
        self.fps = fps
        self.img_size = img_size
        self.source_video = os.path.join("data", "avatars", avatar_id, "source.mp4")

    @abstractmethod
    def load_model(self):
        """Nạp trọng số mô hình (torch / onnx) nếu có."""
        raise NotImplementedError

    @abstractmethod
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        """Trả về khung hình video (BGR hoặc RGB) tiếp theo."""
        raise NotImplementedError

    def has_source_video(self) -> bool:
        return os.path.exists(self.source_video)
