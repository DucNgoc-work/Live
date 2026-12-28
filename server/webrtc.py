import os
import uuid
from typing import Dict, Any, Optional

from config import CONFIG
from server.admin_db import list_avatars as db_list_avatars
from server.rtc_manager import rtc_manager
from server.session_manager import session_manager
from streamout.webrtc import AvatarVideoTrack, AvatarAudioTrack, HAS_WEBRTC_MEDIA
from utils.logger import get_logger

logger = get_logger("WebRTC")

try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    HAS_AIORTC = True
except Exception as exc:
    logger.error(f"Không nạp được aiortc: {exc}")
    HAS_AIORTC = False
    RTCPeerConnection = RTCSessionDescription = None


def _resolve_avatar_video(avatar_id: str) -> str:
    candidates = [
        os.path.join("data", "avatars", avatar_id, "source.mp4"),
        os.path.join("data", "avatars", "chinh", "source.mp4"),
        os.path.join("data", "avatars", "phuongloan", "source.mp4"),
        CONFIG.get("avatar", {}).get("video_path", ""),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return candidates[0]


def _resolve_avatar_model(avatar_id: str, requested_model: Optional[str]) -> str:
    if requested_model and requested_model.strip():
        return requested_model.strip().lower()
    try:
        for row in db_list_avatars():
            if row.get("avatar_id") == avatar_id and row.get("model"):
                return str(row["model"]).strip().lower()
    except Exception:
        pass
    return (CONFIG.get("avatar", {}).get("model") or "wav2lip").strip().lower()


async def handle_offer(
    sdp: str,
    sdp_type: str,
    avatar_id: Optional[str] = None,
    model: Optional[str] = None,
    voice: str = "vi-VN-HoaiMyNeural",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    aid = (avatar_id or CONFIG.get("avatar", {}).get("avatar_id") or "chinh").strip()
    mdl = _resolve_avatar_model(aid, model)
    sid = (session_id or uuid.uuid4().hex[:8]).strip()
    video_path = _resolve_avatar_video(aid)

    pc = None
    audio_track = AvatarAudioTrack()
    video_track = AvatarVideoTrack(video_path, audio_track=audio_track, avatar_id=aid, model=mdl)
    answer_sdp = sdp

    if HAS_AIORTC and HAS_WEBRTC_MEDIA:
        pc = RTCPeerConnection()

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info(f"[{sid}] Trạng thái WebRTC: {pc.connectionState}")
            if pc.connectionState in ("failed", "closed"):
                await rtc_manager.remove(sid, remove_session=False)
                sess = session_manager.get(sid)
                if sess is not None:
                    sess["pc"] = None

        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        await pc.setRemoteDescription(offer)
        pc.addTrack(video_track)
        pc.addTrack(audio_track)

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        answer_sdp = pc.localDescription.sdp

    rtc_manager.create_session(session_id=sid, avatar_id=aid, model=mdl, voice=voice, pc=pc)
    session_manager.register(
        sid=sid,
        avatar_id=aid,
        model=mdl,
        voice=voice,
        transport="webrtc",
        pc=pc,
        video_track=video_track,
        audio_track=audio_track,
    )

    logger.info(f"WebRTC ready: sid={sid}, avatar={aid}, model={mdl}, aiortc={HAS_AIORTC}")
    return {
        "sdp": answer_sdp,
        "type": "answer",
        "sessionid": sid,
        "session_id": sid,
        "avatar_id": aid,
        "model": mdl,
    }


async def cleanup_pcs():
    await rtc_manager.close_all()
    session_manager.clear()
    logger.info("Đã dọn dẹp toàn bộ phiên WebRTC.")
