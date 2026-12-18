import cv2
import numpy as np
from registry import STREAM_REGISTRY
from streamout.base_output import BaseStreamOutput
from utils.logger import get_logger

logger = get_logger("VirtualCam")

@STREAM_REGISTRY.register("virtualcam")
class VirtualCamOutput(BaseStreamOutput):
    def __init__(self, width: int = 640, height: int = 480, fps: int = 25):
        self.width = width
        self.height = height
        self.fps = fps
        self.cam = None

    async def start(self):
        try:
            import pyvirtualcam
            self.cam = pyvirtualcam.Camera(width=self.width, height=self.height, fps=self.fps)
            logger.info(f"Đã mở VirtualCam: {self.cam.device} ({self.width}x{self.height}@{self.fps}fps)")
        except ImportError:
            logger.warning("Chưa cài pyvirtualcam (chạy: pip install pyvirtualcam).")
        except Exception as exc:
            logger.error(f"Không mở được VirtualCam: {exc}")

    def send_frame(self, frame_bgr: np.ndarray):
        if self.cam is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self.cam.send(rgb)
            self.cam.sleep_until_next_frame()

    async def stop(self):
        if self.cam is not None:
            self.cam.close()
            self.cam = None
        logger.info("Đã dừng VirtualCam Output.")
