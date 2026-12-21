import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger("VirtualCam")

try:
    import pyvirtualcam
    HAS_VIRTUALCAM = True
except ImportError:
    pyvirtualcam = None
    HAS_VIRTUALCAM = False


def list_virtual_backends() -> list:
    if not HAS_VIRTUALCAM:
        return []
    return ["obs", "unitycapture"]


class VirtualCamOutput:
    """Đẩy khung hình nhân vật ra OBS Virtual Camera trên Windows."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 25,
        backend: str = "obs",
        device: Optional[str] = None,
        mirror: bool = False,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.backend = backend or "obs"
        self.device = device
        self.mirror = mirror

        self._cam = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frames_sent = 0
        self._started_at: Optional[float] = None
        self._last_error: str = ""

    def _prepare_frame(self, bgr_frame: np.ndarray) -> np.ndarray:
        if bgr_frame is None:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        frame = bgr_frame
        if self.mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            scale = min(self.width / w, self.height / h)
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            y_off = (self.height - new_h) // 2
            x_off = (self.width - new_w) // 2
            canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
            frame = canvas

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def start(self, avatar: Any = None) -> Dict[str, Any]:
        if not HAS_VIRTUALCAM:
            self._last_error = "Chưa cài đặt pyvirtualcam (chạy: pip install pyvirtualcam)."
            raise RuntimeError(self._last_error)

        if self._running:
            return self.get_status()

        kwargs: Dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "fmt": pyvirtualcam.PixelFormat.RGB,
        }
        if self.backend:
            kwargs["backend"] = self.backend
        if self.device:
            kwargs["device"] = self.device

        try:
            self._cam = pyvirtualcam.Camera(**kwargs)
        except Exception as exc:
            self._last_error = str(exc)
            logger.error(f"Không mở được OBS Virtual Camera: {exc}")
            raise

        self._running = True
        self._frames_sent = 0
        self._started_at = time.time()
        self._last_error = ""
        logger.info(
            f"Đã bật Virtual Camera: {self._cam.device} ({self.width}x{self.height} @ {self.fps}fps)"
        )

        if avatar is not None:
            self._thread = threading.Thread(
                target=self._loop_from_avatar, args=(avatar,), daemon=True
            )
            self._thread.start()

        return self.get_status()

    def _loop_from_avatar(self, avatar: Any) -> None:
        while self._running and self._cam is not None:
            try:
                frame = avatar.get_next_video_frame()
                self.push_frame(frame)
                self._cam.sleep_until_next_frame()
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning(f"Lỗi đẩy khung hình VirtualCam: {exc}")
                time.sleep(0.05)

    def push_frame(self, bgr_frame: np.ndarray) -> None:
        if not self._running or self._cam is None:
            return
        rgb = self._prepare_frame(bgr_frame)
        with self._lock:
            self._latest_frame = rgb
            self._cam.send(rgb)
            self._frames_sent += 1

    async def push_video(self, frame: np.ndarray) -> None:
        self.push_frame(frame)

    async def push_audio(self, pcm_chunk: Any) -> None:
        return None

    def stop(self) -> Dict[str, Any]:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
            logger.info("Đã dừng Virtual Camera.")

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        uptime = round(time.time() - self._started_at, 1) if (self._running and self._started_at) else 0.0
        return {
            "available": HAS_VIRTUALCAM,
            "running": self._running,
            "device": getattr(self._cam, "device", self.device or "OBS Virtual Camera"),
            "backend": self.backend,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "mirror": self.mirror,
            "frames_sent": self._frames_sent,
            "uptime_sec": uptime,
            "error": self._last_error,
        }


VirtualCamStreamer = VirtualCamOutput


virtualcam_streamer = VirtualCamOutput()
