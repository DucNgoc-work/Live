import numpy as np

class VirtualCamStreamer:
    """Xuất khung hình video avatar ra Webcam ảo (OBS Virtual Camera)."""
    def __init__(self, width: int = 512, height: int = 512, fps: int = 25):
        self.width = width
        self.height = height
        self.fps = fps
        self.cam = None

    def start(self):
        import pyvirtualcam
        self.cam = pyvirtualcam.Camera(width=self.width, height=self.height, fps=self.fps)

    def push_frame(self, frame_rgb: np.ndarray):
        if self.cam:
            self.cam.send(frame_rgb)
            self.cam.sleep_until_next_frame()

    def stop(self):
        if self.cam:
            self.cam.close()
            self.cam = None
