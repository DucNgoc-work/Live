from typing import Dict, Any
from utils.logger import get_logger

logger = get_logger("VirtualCam")


class VirtualCamStreamer:
    def __init__(self):
        self.running = False
        self.device = ""
        self.session_id = ""

    def start(self, device: str = "OBS Virtual Camera", session_id: str = "") -> Dict[str, Any]:
        self.device = device.strip()
        self.session_id = session_id.strip()
        self.running = True
        logger.info(f"VirtualCam start: device={self.device!r}, sid={self.session_id!r}")
        return {"status": "running", "device": self.device}

    def stop(self) -> Dict[str, Any]:
        self.running = False
        logger.info("VirtualCam stopped")
        return {"status": "stopped"}

    def status(self) -> Dict[str, Any]:
        return {"running": self.running, "device": self.device, "sessionid": self.session_id}


virtualcam_streamer = VirtualCamStreamer()
