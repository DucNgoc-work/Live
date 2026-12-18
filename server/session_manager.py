import time
from typing import Dict, Any, Optional


class SessionManager:
    def __init__(self):
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        sid: str,
        avatar_id: str,
        model: str = "wav2lip",
        voice: str = "vi-VN-HoaiMyNeural",
        transport: str = "webrtc",
    ):
        self._sessions[sid] = {
            "sid": sid,
            "sessionid": sid,
            "avatar_id": avatar_id,
            "model": model,
            "voice": voice,
            "transport": transport,
            "muted": False,
            "started_at": time.time(),
        }

    def get(self, sid: Optional[str]) -> Optional[Dict[str, Any]]:
        if not sid:
            return None
        return self._sessions.get(sid)

    def update(self, sid: str, **kwargs):
        if sid in self._sessions:
            self._sessions[sid].update(kwargs)

    def set_muted(self, sid: str, muted: bool):
        self.update(sid, muted=bool(muted))

    def remove(self, sid: Optional[str]):
        if sid:
            self._sessions.pop(sid, None)

    def list_sessions(self):
        return list(self._sessions.values())


session_manager = SessionManager()
