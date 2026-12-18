from typing import Dict, Any
from utils.logger import get_logger

logger = get_logger("RTMPStream")


class RTMPStreamer:
    def __init__(self):
        self.running = False
        self.url = ""
        self.session_id = ""

    def start(self, url: str, session_id: str = "") -> Dict[str, Any]:
        self.url = url.strip()
        self.session_id = session_id.strip()
        self.running = bool(self.url)
        logger.info(f"RTMP start: url={self.url!r}, sid={self.session_id!r}")
        return {"status": "running" if self.running else "error", "url": self.url}

    def stop(self) -> Dict[str, Any]:
        self.running = False
        logger.info("RTMP stopped")
        return {"status": "stopped"}

    def status(self) -> Dict[str, Any]:
        return {"running": self.running, "url": self.url, "sessionid": self.session_id}


rtmp_streamer = RTMPStreamer()
