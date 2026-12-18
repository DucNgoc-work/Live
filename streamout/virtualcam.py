from registry import STREAM_REGISTRY
from streamout.base_output import BaseStreamOutput
from utils.logger import get_logger

logger = get_logger("VirtualCam")

@STREAM_REGISTRY.register("virtualcam")
class VirtualCamOutput(BaseStreamOutput):
    def __init__(self, fps: int = 25):
        self.fps = fps

    async def start(self):
        logger.info(f"VirtualCam Output sẵn sàng (fps={self.fps}).")

    async def stop(self):
        logger.info("Đã dừng VirtualCam Output.")
