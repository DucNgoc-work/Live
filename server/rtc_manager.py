import uuid
from typing import Dict
from server.session_manager import session_manager
from utils.logger import get_logger

logger = get_logger("RTCManager")


class RTCManager:
    """Quản lý tập trung các kết nối WebRTC (RTCPeerConnection)."""

    def __init__(self):
        self._pcs: Dict[str, object] = {}

    def add(
        self,
        sid: str,
        pc: object,
        avatar_id: str = "phuongloan",
        model: str = "wav2lip",
        voice: str = "vi-VN-HoaiMyNeural",
    ):
        self._pcs[sid] = pc
        session_manager.register(
            sid=sid,
            avatar_id=avatar_id,
            model=model,
            voice=voice,
            transport="webrtc",
        )
        logger.info(f"Đã thêm phiên WebRTC SID={sid} (avatar={avatar_id}, model={model})")

    def create_session(
        self,
        session_id: str | None = None,
        avatar_id: str = "phuongloan",
        model: str = "wav2lip",
        voice: str = "vi-VN-HoaiMyNeural",
        pc: object | None = None,
    ) -> str:
        sid = session_id or uuid.uuid4().hex[:8]
        if pc is not None:
            self._pcs[sid] = pc
        session_manager.register(
            sid=sid,
            avatar_id=avatar_id,
            model=model,
            voice=voice,
            transport="webrtc",
        )
        logger.info(f"Đã tạo phiên WebRTC SID={sid} (avatar={avatar_id}, model={model})")
        return sid

    def get(self, sid: str):
        return self._pcs.get(sid)

    def get_session(self, sid: str):
        if hasattr(session_manager, "get"):
            return session_manager.get(sid)
        for s in session_manager.list_sessions():
            if s.get("sid") == sid:
                return s
        return None

    async def remove(self, sid: str, remove_session: bool = True):
        pc = self._pcs.pop(sid, None)
        if remove_session:
            session_manager.remove(sid)
        if pc is not None:
            try:
                await pc.close()
            except Exception as e:
                logger.warning(f"Lỗi khi đóng PC SID={sid}: {e}")
        logger.info(f"Đã đóng kết nối WebRTC SID={sid} (giữ phiên={not remove_session})")

    async def close_all(self):
        for sid in list(self._pcs.keys()):
            await self.remove(sid)

    def count(self) -> int:
        return len(self._pcs)


rtc_manager = RTCManager()
