import time
from typing import Dict, Any

class SessionManager:
    def __init__(self):
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def register(self, sid: str, avatar_id: str, model: str = "wav2lip", voice: str = "vi-VN-HoaiMyNeural", transport: str = "webrtc"):
        self._sessions[sid] = {
            "sid": sid,
            "avatar_id": avatar_id,
            "model": model,
            "voice": voice,
            "transport": transport,
            "muted": False,
            "started_at": time.time(),
        }

    def remove(self, sid: str):
        self._sessions.pop(sid, None)

    def list_sessions(self):
        return list(self._sessions.values())

session_manager = SessionManager()
