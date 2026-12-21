import asyncio
import os
import uuid
from typing import Any, Dict, Optional

from config import CONFIG
from server.rtc_manager import rtc_manager
from server.session_manager import session_manager
from streamout.webrtc import AvatarAudioTrack, AvatarVideoTrack, HAS_WEBRTC_MEDIA
from utils.logger import get_logger

logger = get_logger("WebRTC")

try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    HAS_AIORTC = True
except Exception:
    HAS_AIORTC = False
    RTCPeerConnection = RTCSessionDescription = None


def _resolve_avatar_video(avatar_id: str) -> str:
    candidates = [
        os.path.join("data", "avatars", avatar_id, "source.mp4"),
        os.path.join("data", "avatars", "phuongloan", "source.mp4"),
        CONFIG.get("avatar", {}).get("video_path", ""),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return candidates[0]


async def handle_offer(
    sdp: str,
    sdp_type: str,
    avatar_id: Optional[str] = None,
    model: str = "wav2lip",
    voice: str = "vi-VN-HoaiMyNeural",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    aid = (avatar_id or CONFIG.get("avatar", {}).get("name") or "phuongloan").strip()
    sid = (session_id or uuid.uuid4().hex[:8]).strip()
    video_path = _resolve_avatar_video(aid)

    pc = None
    video_track = None
    audio_track = None
    answer_sdp = sdp
    answer_type = "answer"

    if HAS_AIORTC and HAS_WEBRTC_MEDIA:
        pc = RTCPeerConnection()
        video_track = AvatarVideoTrack(video_path)
        audio_track = AvatarAudioTrack()
        pc.addTrack(video_track)
        pc.addTrack(audio_track)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc.connectionState in ("failed", "closed"):
                for tr in (video_track, audio_track):
                    if tr is not None and hasattr(tr, "stop"):
                        try:
                            tr.stop()
                        except Exception:
                            pass
                session_manager.remove(sid)
                await rtc_manager.remove(sid)

        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        answer_sdp = pc.localDescription.sdp
        answer_type = pc.localDescription.type

    rtc_manager.create_session(
        session_id=sid,
        avatar_id=aid,
        model=model,
        voice=voice,
        pc=pc,
    )
    session_manager.register(
        sid=sid,
        avatar_id=aid,
        model=model,
        voice=voice,
        transport="webrtc",
        pc=pc,
        video_track=video_track,
        audio_track=audio_track,
    )

    logger.info(f"WebRTC offer ready: sid={sid}, avatar={aid}, video={video_path}, aiortc={HAS_AIORTC}")
    return {
        "sdp": answer_sdp,
        "type": answer_type,
        "sessionid": sid,
        "session_id": sid,
        "avatar_id": aid,
    }


async def cleanup_pcs():
    pcs = list(session_manager.all_pcs())
    if pcs:
        await asyncio.gather(*(pc.close() for pc in pcs), return_exceptions=True)
    session_manager.clear()
    await rtc_manager.close_all()
    logger.info("Đã dọn dẹp toàn bộ phiên WebRTC.")
