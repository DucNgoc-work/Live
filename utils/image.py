import cv2
import numpy as np


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Thay đổi kích thước khung hình (INTER_AREA khi thu nhỏ, INTER_LANCZOS4 khi phóng to)."""
    h, w = frame.shape[:2]
    interp = cv2.INTER_AREA if (width < w or height < h) else cv2.INTER_LANCZOS4
    return cv2.resize(frame, (width, height), interpolation=interp)


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def make_placeholder(width: int = 512, height: int = 512, text: str = "LiveTalking") -> np.ndarray:
    """Tạo khung hình nền chờ khi chưa tìm thấy video nguồn."""
    img = np.full((height, width, 3), (238, 242, 249), dtype=np.uint8)
    cv2.putText(
        img, text, (max(20, width // 6), height // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (67, 83, 216), 2, cv2.LINE_AA
    )
    return img
