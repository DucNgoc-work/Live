import time
import uuid
from typing import Any, Dict, Iterable, List, Optional


class SessionManager:
    """Quản lý phiên WebRTC/HTTP, track media và tự động dọn dẹp phiên cũ/không hoạt động."""

    def __init__(self):
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def create(
        self,
        pc: Any,
        video_track: Any = None,
        audio_track: Any = None,
        avatar_id: str = "minhthu",
        model: str = "ultralight",
        voice: str = "data/avatars/minhthu/ref_voice.wav",
        transport: str = "webrtc",
        sid: Optional[str] = None,
    ) -> str:
        session_id = (sid or uuid.uuid4().hex[:8]).strip()
        now = time.time()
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
            "started_at": now,
            "last_seen": now,
        }
        return session_id

    def register(
        self,
        sid: str,
        avatar_id: str = "minhthu",
        model: str = "ultralight",
        voice: str = "data/avatars/minhthu/ref_voice.wav",
        transport: str = "webrtc",
        pc: Any = None,
        video_track: Any = None,
        audio_track: Any = None,
    ):
        now = time.time()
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
            "started_at": existing.get("started_at", now),
            "last_seen": now,
        }

    def touch(self, sid: Optional[str]):
        if sid and sid in self._sessions:
            self._sessions[sid]["last_seen"] = time.time()

    def get(self, sid: Optional[str]) -> Optional[Dict[str, Any]]:
        if not sid:
            return None
        return self._sessions.get(sid)

    def remove(self, sid: Optional[str]):
        if sid:
            self._sessions.pop(sid, None)

    def prune_stale(self, max_idle_sec: float = 120.0, all_inactive: bool = False) -> List[str]:
        """Xóa các phiên thử nghiệm (verify_*), phiên WebRTC đã đóng, hoặc phiên không hoạt động quá hạn."""
        now = time.time()
        removed: List[str] = []
        for sid, s in list(self._sessions.items()):
            pc = s.get("pc")
            pc_state = getattr(pc, "connectionState", None) if pc is not None else None
            pc_closed = (pc is None) or (pc_state in ("closed", "failed", "disconnected"))
            idle_sec = now - float(s.get("last_seen") or s.get("started_at") or now)
            is_verify = sid.startswith("verify_")

            should_remove = False
            if all_inactive and pc_closed:
                should_remove = True
            elif is_verify and idle_sec > 15.0:
                should_remove = True
            elif s.get("mjpeg_disconnected_at") and (now - float(s["mjpeg_disconnected_at"])) > 15.0 and pc_closed:
                should_remove = True
            elif pc_closed and idle_sec > float(max_idle_sec):
                should_remove = True

            if should_remove:
                self._sessions.pop(sid, None)
                removed.append(sid)
        return removed

    def all_pcs(self) -> Iterable[Any]:
        return [s["pc"] for s in self._sessions.values() if s.get("pc") is not None]

    def clear(self):
        self._sessions.clear()

    def list_sessions(self):
        return list(self._sessions.values())


session_manager = SessionManager()
