from registry import STREAM_REGISTRY
from streamout.base_output import BaseStreamOutput
from utils.logger import get_logger

logger = get_logger("RTMP")

@STREAM_REGISTRY.register("rtmp")
class RTMPOutput(BaseStreamOutput):
    def __init__(self, push_url: str = ""):
        self.push_url = push_url

    async def start(self):
        logger.info(f"RTMP Output sẵn sàng (url={self.push_url or 'chưa cấu hình'}).")

    async def stop(self):
        logger.info("Đã dừng RTMP Output.")
