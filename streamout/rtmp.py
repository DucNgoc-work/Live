import subprocess
import numpy as np
from registry import STREAM_REGISTRY
from streamout.base_output import BaseStreamOutput
from utils.logger import get_logger

logger = get_logger("RTMP")

@STREAM_REGISTRY.register("rtmp")
class RTMPOutput(BaseStreamOutput):
    def __init__(self, push_url: str = "", width: int = 640, height: int = 480, fps: int = 25):
        self.push_url = push_url
        self.width = width
        self.height = height
        self.fps = fps
        self.process = None

    async def start(self):
        if not self.push_url:
            logger.warning("Chưa cấu hình push_url cho RTMP -> bỏ qua khởi tạo FFmpeg.")
            return
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-tune", "zerolatency",
            "-f", "flv",
            self.push_url,
        ]
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        logger.info(f"Đã bắt đầu đẩy luồng RTMP tới: {self.push_url}")

    def write_frame(self, frame_bgr: np.ndarray):
        if self.process and self.process.stdin:
            try:
                self.process.stdin.write(frame_bgr.tobytes())
            except BrokenPipeError:
                logger.error("Mất kết nối pipe FFmpeg RTMP.")

    async def stop(self):
        if self.process:
            if self.process.stdin:
                self.process.stdin.close()
            self.process.terminate()
            self.process.wait(timeout=5)
            self.process = None
        logger.info("Đã dừng RTMP Output.")
