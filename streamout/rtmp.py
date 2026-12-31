import shutil
import subprocess
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger("RTMPOutput")


class RTMPOutput:
    """Đẩy luồng khung hình nhân vật ra máy chủ RTMP (SRS / OBS / Live platform) qua FFmpeg."""

    def __init__(
        self,
        rtmp_url: str = "rtmp://127.0.0.1:1935/live/livestream",
        width: int = 1280,
        height: int = 720,
        fps: int = 25,
        bitrate: str = "2000k",
        preset: str = "ultrafast",
    ):
        self.rtmp_url = rtmp_url
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.bitrate = bitrate
        self.preset = preset

        self._proc: Optional[subprocess.Popen] = None
        self._running = False
        self._lock = threading.Lock()
        self._frames_sent = 0
        self._started_at: Optional[float] = None
        self._last_error = ""

    def _build_ffmpeg_cmd(self) -> list:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("Không tìm thấy 'ffmpeg' trong PATH. Hãy cài FFmpeg để đẩy luồng RTMP.")

        return [
            ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
            "-f", "lavfi",
            "-i", "anullsrc=channel_layout=mono:sample_rate=44100",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", self.preset,
            "-tune", "zerolatency",
            "-crf", "18",
            "-maxrate", self.bitrate,
            "-bufsize", self.bitrate,
            "-g", str(self.fps * 2),
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-f", "flv",
            self.rtmp_url,
        ]

    def start(self) -> Dict[str, Any]:
        if self._running:
            return self.get_status()

        cmd = self._build_ffmpeg_cmd()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            self._last_error = str(exc)
            logger.error(f"Không khởi chạy được tiến trình FFmpeg RTMP: {exc}")
            raise

        self._running = True
        self._frames_sent = 0
        self._started_at = time.time()
        self._last_error = ""
        logger.info(f"Đã bắt đầu đẩy luồng RTMP tới {self.rtmp_url} ({self.width}x{self.height}@{self.fps}fps)")
        return self.get_status()

    def push_frame(self, bgr_frame: np.ndarray) -> None:
        if not self._running or self._proc is None or self._proc.stdin is None:
            return

        if bgr_frame is None:
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        else:
            h, w = bgr_frame.shape[:2]
            frame = (
                cv2.resize(bgr_frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                if (w != self.width or h != self.height)
                else bgr_frame
            )

        with self._lock:
            try:
                self._proc.stdin.write(frame.tobytes())
                self._frames_sent += 1
            except BrokenPipeError as exc:
                self._last_error = f"Kết nối RTMP bị ngắt: {exc}"
                logger.warning(self._last_error)
                self.stop()

    async def push_video(self, frame: np.ndarray) -> None:
        self.push_frame(frame)

    async def push_audio(self, pcm_chunk: Any) -> None:
        return None

    def stop(self) -> Dict[str, Any]:
        self._running = False
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            logger.info("Đã dừng luồng RTMP.")
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        uptime = round(time.time() - self._started_at, 1) if (self._running and self._started_at) else 0.0
        return {
            "running": self._running,
            "rtmp_url": self.rtmp_url,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frames_sent": self._frames_sent,
            "uptime_sec": uptime,
            "error": self._last_error,
        }


RTMPStreamer = RTMPOutput


rtmp_streamer = RTMPOutput()
