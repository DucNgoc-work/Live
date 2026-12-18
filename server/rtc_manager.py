import asyncio
from aiortc import RTCPeerConnection, RTCSessionDescription
from avatars import create_avatar
from streamout.webrtc import WebRTCOutput
from server.session_manager import session_manager
from config import CONFIG

class RTCManager:
    async def create_session(self, sdp: str, sdp_type: str, avatar_id: str | None = None) -> dict:
        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        pc = RTCPeerConnection()

        aid = avatar_id or CONFIG["avatar"]["avatar_id"]
        video_path = f"data/avatars/{aid}/source.mp4"
        avatar = create_avatar(
            model=CONFIG["avatar"]["model"],
            avatar_id=aid,
            video_path=video_path,
        )

        output = WebRTCOutput(avatar)
        video_track, audio_track = await output.start()
        pc.addTrack(video_track)
        pc.addTrack(audio_track)

        session_id = session_manager.create(pc, video_track, audio_track, aid)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc.connectionState in ("failed", "closed"):
                await output.stop()
                await pc.close()
                session_manager.remove(session_id)

        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "sessionid": session_id,
            "avatar_id": aid,
        }

    async def close_all(self):
        pcs = session_manager.all_pcs()
        if pcs:
            await asyncio.gather(*(pc.close() for pc in pcs), return_exceptions=True)
        session_manager.clear()

rtc_manager = RTCManager()
