import uuid

class SessionManager:
    def __init__(self):
        self._sessions = {}

    def create(self, pc, video_track, audio_track, avatar_id: str) -> str:
        session_id = uuid.uuid4().hex[:8]
        self._sessions[session_id] = {
            "pc": pc,
            "video_track": video_track,
            "audio_track": audio_track,
            "avatar_id": avatar_id,
            "history": [],
        }
        return session_id

    def get(self, session_id: str):
        return self._sessions.get(session_id)

    def remove(self, session_id: str):
        self._sessions.pop(session_id, None)

    def list_sessions(self) -> list:
        return [
            {"session_id": sid, "avatar_id": s["avatar_id"], "state": s["pc"].connectionState}
            for sid, s in self._sessions.items()
        ]

    def all_pcs(self):
        return [s["pc"] for s in self._sessions.values()]

    def clear(self):
        self._sessions.clear()

session_manager = SessionManager()
