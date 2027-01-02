import asyncio
import os
import uuid
from typing import Dict, Any, Optional

from avatars import create_avatar
from avatars.base_avatar import release_other_models
from config import CONFIG
from server.admin_db import list_avatars as db_list_avatars
from server.rtc_manager import rtc_manager
from server.session_manager import session_manager
from streamout.webrtc import AvatarVideoTrack, AvatarAudioTrack, HAS_WEBRTC_MEDIA, configure_webrtc_bitrate, patch_aiortc_dtls
from utils.logger import get_logger

logger = get_logger("WebRTC")

try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.rtcrtpsender import RTCRtpSender
    HAS_AIORTC = True
except Exception as exc:
    logger.error(f"Không nạp được aiortc: {exc}")
    HAS_AIORTC = False
    RTCPeerConnection = RTCSessionDescription = RTCRtpSender = None

# Cache instance avatar đã nạp + làm nóng sẵn để /offer trả lời tức thì (<0.3s), không bị timeout giải mã WebRTC
_PREWARMED_AVATARS: Dict[tuple[str, str], Any] = {}
_AVATAR_LOAD_LOCK = asyncio.Lock()


def _resolve_avatar_video(avatar_id: str) -> str:
    """Video nguồn của đúng nhân vật này. Thiếu thì trả về đường dẫn cũ để nơi gọi báo lỗi, không mượn video người khác."""
    return os.path.join("data", "avatars", avatar_id, "source.mp4")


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


def _build_and_warmup_avatar(avatar_id: str, model: str, video_path: str, fps: int):
    av = create_avatar(model=model, avatar_id=avatar_id, video_path=video_path, fps=fps)
    if hasattr(av, "warmup"):
        av.warmup()
    return av


async def _get_or_create_avatar(avatar_id: str, model: str, video_path: str, fps: int):
    key = (avatar_id, model)
    cached = _PREWARMED_AVATARS.get(key)
    if cached is not None:
        _PREWARMED_AVATARS[key] = _PREWARMED_AVATARS.pop(key)  # đánh dấu vừa dùng
        return cached
    async with _AVATAR_LOAD_LOCK:
        cached = _PREWARMED_AVATARS.get(key)
        if cached is not None:
            return cached
        # Chỉ giữ nhân vật dùng cùng model, để hai model khẩu hình không cùng chiếm VRAM
        for other in [k for k in _PREWARMED_AVATARS if k[1] != model]:
            del _PREWARMED_AVATARS[other]
        release_other_models(keep=model)
        av = await asyncio.to_thread(_build_and_warmup_avatar, avatar_id, model, video_path, fps)
        # Mỗi nhân vật giữ ~0.7GB khung hình trong RAM nên chỉ giữ 2 người dùng gần nhất
        while len(_PREWARMED_AVATARS) >= 2:
            _PREWARMED_AVATARS.pop(next(iter(_PREWARMED_AVATARS)))
        _PREWARMED_AVATARS[key] = av
        return av


async def prewarm_default_avatar(avatar_id: str = "phuongloan", model: str = "wav2lip"):
    """Nạp và làm nóng sẵn avatar mặc định ngay khi server khởi chạy để WebRTC giải mã ngay khung đầu."""
    try:
        video_path = _resolve_avatar_video(avatar_id)
        fps = int((CONFIG.get("webrtc", {}) or {}).get("video_fps") or 25)
        await _get_or_create_avatar(avatar_id, model, video_path, fps)
        logger.info(f"Đã làm nóng sẵn avatar '{avatar_id}' (model={model}) cho WebRTC.")
    except Exception as exc:
        logger.warning(f"Bỏ qua prewarm avatar '{avatar_id}': {exc}")


def _prefer_vp8_video_codec(pc: Any):
    """
    Ưu tiên codec VP8 trên Windows CPU:
    Chrome/Edge giải mã VP8 phần mềm cực ổn định (không lỗi profile H264 của PyAV/libx264)
    và mã hóa nhanh gấp đôi trên CPU.
    """
    if RTCRtpSender is None:
        return
    try:
        caps = RTCRtpSender.getCapabilities("video")
        if not caps or not caps.codecs:
            return
        vp8 = [c for c in caps.codecs if c.mimeType.lower() == "video/vp8"]
        h264 = [c for c in caps.codecs if c.mimeType.lower() == "video/h264"]
        others = [c for c in caps.codecs if c.mimeType.lower() not in ("video/vp8", "video/h264")]
        ordered = vp8 + h264 + others
        if not ordered:
            return
        for transceiver in pc.getTransceivers():
            if transceiver.kind == "video" and hasattr(transceiver, "setCodecPreferences"):
                transceiver.setCodecPreferences(ordered)
    except Exception as exc:
        logger.debug(f"Không đặt được ưu tiên codec VP8: {exc}")


async def _wait_ice_gathering(pc: Any, timeout: float = 1.5):
    if pc.iceGatheringState == "complete":
        return
    done = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def _on_ice_gather():
        if pc.iceGatheringState == "complete":
            done.set()

    try:
        await asyncio.wait_for(done.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass


def _inject_video_bitrate_sdp(sdp: str, max_kbps: int = 3500) -> str:
    """Chèn b=AS:<kbps> vào phần m=video của SDP để trình duyệt nhận đủ bitrate 2.5-4 Mbps không vỡ hạt."""
    if not sdp or max_kbps <= 0:
        return sdp
    lines = sdp.splitlines()
    out = []
    in_video = False
    has_b_as = False
    for line in lines:
        if line.startswith("m=video"):
            in_video = True
            has_b_as = False
            out.append(line)
            continue
        if line.startswith("m=") and not line.startswith("m=video"):
            in_video = False
        if in_video and line.startswith("b=AS:"):
            out.append(f"b=AS:{max_kbps}")
            has_b_as = True
            continue
        out.append(line)
        if in_video and line.startswith("c=IN") and not has_b_as:
            out.append(f"b=AS:{max_kbps}")
            has_b_as = True
    return "\r\n".join(out) + "\r\n"


async def handle_offer(
    sdp: str,
    sdp_type: str,
    avatar_id: Optional[str] = None,
    model: Optional[str] = None,
    voice: str = "vi-VN-HoaiMyNeural",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    aid = (avatar_id or CONFIG.get("avatar", {}).get("default_id") or CONFIG.get("avatar", {}).get("name") or "phuongloan").strip()
    mdl = _resolve_avatar_model(aid, model)
    sid = (session_id or uuid.uuid4().hex[:8]).strip()
    video_path = _resolve_avatar_video(aid)
    fps = int((CONFIG.get("webrtc", {}) or {}).get("video_fps") or 25)

    # Nạp avatar trên worker thread + tái sử dụng cache -> KHÔNG chặn event loop của WebRTC
    avatar_instance = await _get_or_create_avatar(aid, mdl, video_path, fps)

    pc = None
    audio_track = AvatarAudioTrack()
    video_track = AvatarVideoTrack(
        video_path,
        audio_track=audio_track,
        avatar_id=aid,
        model=mdl,
        fps=fps,
        avatar_instance=avatar_instance,
    )
    answer_sdp = sdp

    if HAS_AIORTC and HAS_WEBRTC_MEDIA:
        patch_aiortc_dtls()
        _, _, max_bps = configure_webrtc_bitrate()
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
        _prefer_vp8_video_codec(pc)

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        await _wait_ice_gathering(pc, timeout=min(1.5, float((CONFIG.get("webrtc", {}) or {}).get("ice_gather_timeout") or 1.5)))
        answer_sdp = _inject_video_bitrate_sdp(pc.localDescription.sdp, max_kbps=max(2500, max_bps // 1000))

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
