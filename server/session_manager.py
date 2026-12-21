import time
import uuid
from typing import Any, Dict, Iterable, Optional


class SessionManager:
    """Quản lý phiên WebRTC/HTTP, track media và dọn dẹp kết nối."""

    def __init__(self):
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def create(
        self,
        pc: Any,
        video_track: Any = None,
        audio_track: Any = None,
        avatar_id: str = "phuongloan",
        model: str = "wav2lip",
        voice: str = "vi-VN-HoaiMyNeural",
        transport: str = "webrtc",
        sid: Optional[str] = None,
    ) -> str:
        session_id = (sid or uuid.uuid4().hex[:8]).strip()
        self._sessions[session_id] = {
            "sid": session_id,
            "sessionid": session_id,
            "pc": pc,
            "video_track": video_track,
            "audio_track": audio_track,
            "avatar_id": avatar_id,
            "model": model,
            "voice": voice,
            "transport": transport,
            "muted": False,
            "started_at": time.time(),
        }
        return session_id

    def register(
        self,
        sid: str,
        avatar_id: str = "phuongloan",
        model: str = "wav2lip",
        voice: str = "vi-VN-HoaiMyNeural",
        transport: str = "webrtc",
        pc: Any = None,
        video_track: Any = None,
        audio_track: Any = None,
    ):
        existing = self._sessions.get(sid, {})
        self._sessions[sid] = {
            **existing,
            "sid": sid,
            "sessionid": sid,
            "pc": pc if pc is not None else existing.get("pc"),
            "video_track": video_track if video_track is not None else existing.get("video_track"),
            "audio_track": audio_track if audio_track is not None else existing.get("audio_track"),
            "avatar_id": avatar_id,
            "model": model,
            "voice": voice,
            "transport": transport,
            "muted": existing.get("muted", False),
            "started_at": existing.get("started_at", time.time()),
        }

    def get(self, sid: Optional[str]) -> Optional[Dict[str, Any]]:
        if not sid:
            return None
        return self._sessions.get(sid)

    def remove(self, sid: Optional[str]):
        if sid:
            self._sessions.pop(sid, None)

    def all_pcs(self) -> Iterable[Any]:
        return [s["pc"] for s in self._sessions.values() if s.get("pc") is not None]

    def clear(self):
        self._sessions.clear()

    def list_sessions(self):
        return list(self._sessions.values())


session_manager = SessionManager()
