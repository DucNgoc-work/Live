import subprocess
import numpy as np

class RTMPStreamer:
    """Đẩy khung hình video (RGB/BGR) sang RTMP server bằng FFmpeg."""
    def __init__(self, rtmp_url: str, width: int = 512, height: int = 512, fps: int = 25):
        self.rtmp_url = rtmp_url
        self.width = width
        self.height = height
        self.fps = fps
        self.proc = None

    def start(self):
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "veryfast",
            "-f", "flv",
            self.rtmp_url,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def push_frame(self, frame: np.ndarray):
        if self.proc and self.proc.stdin:
            self.proc.stdin.write(frame.tobytes())

    def stop(self):
        if self.proc:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=5)
            self.proc = None
