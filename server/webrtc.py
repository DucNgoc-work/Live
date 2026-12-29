import asyncio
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

_DTLS_PATCHED = False


def _patch_aiortc_dtls():
    """Sửa lỗi bắt tay DTLS trên aiortc 1.15 + OpenSSL 4.x:
    OpenSSL 4.x mặc định đàm phán DTLS 1.3/ML-KEM tạo flight >1500B, còn _write_ssl()
    chỉ gọi bio_read(1500) nên làm đứt gói UDP. Giới hạn DTLS 1.2 + MTU 1200 + đọc trọn datagram."""
    global _DTLS_PATCHED
    if _DTLS_PATCHED or not HAS_AIORTC:
        return
    try:
        from OpenSSL import SSL
        from OpenSSL._util import lib as _ssl_lib
        from aiortc.rtcdtlstransport import RTCCertificate, RTCDtlsTransport

        orig_create_ctx = RTCCertificate._create_ssl_context

        def _patched_create_ctx(self, srtp_profiles):
            ctx = orig_create_ctx(self, srtp_profiles)
            try:
                ctx.set_max_proto_version(0xFEFD)  # DTLS 1.2 (tương thích Chrome/Edge/Firefox)
            except Exception:
                pass
            try:
                ctx.set_options(SSL.OP_NO_QUERY_MTU)
            except Exception:
                pass
            return ctx

        orig_start = RTCDtlsTransport.start

        async def _patched_start(self, remoteParameters):
            orig_do = self._do_handshake

            async def _wrap_do():
                if self._ssl is not None and hasattr(_ssl_lib, "SSL_set_mtu"):
                    try:
                        self._ssl.set_options(SSL.OP_NO_QUERY_MTU)
                        _ssl_lib.SSL_set_mtu(self._ssl._ssl, 1200)
                    except Exception:
                        pass
                return await orig_do()

            self._do_handshake = _wrap_do
            return await orig_start(self, remoteParameters)

        async def _patched_write_ssl(self):
            while True:
                try:
                    data = self._ssl.bio_read(65535)
                except SSL.Error:
                    break
                if not data:
                    break
                await self.transport._send(data)
                self._RTCDtlsTransport__tx_bytes += len(data)
                self._RTCDtlsTransport__tx_packets += 1

        RTCCertificate._create_ssl_context = _patched_create_ctx
        RTCDtlsTransport.start = _patched_start
        RTCDtlsTransport._write_ssl = _patched_write_ssl
        _DTLS_PATCHED = True
        logger.info("Đã áp dụng bản vá DTLS 1.2 (MTU 1200, full-datagram) cho aiortc.")
    except Exception as exc:
        logger.warning(f"Không áp dụng được bản vá DTLS: {exc}")


_patch_aiortc_dtls()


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
    fps = int(CONFIG.get("webrtc", {}).get("video_fps", 25) or 25)
    ref_wav_candidate = os.path.join("data", "avatars", aid, "ref.wav")
    resolved_voice = (
        ref_wav_candidate.replace("\\", "/")
        if os.path.isfile(ref_wav_candidate)
        else voice
    )

    pc = None
    audio_track = AvatarAudioTrack(video_fps=fps)
    video_track = await asyncio.to_thread(
        AvatarVideoTrack, video_path, audio_track, aid, mdl, fps
    )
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

    rtc_manager.create_session(session_id=sid, avatar_id=aid, model=mdl, voice=resolved_voice, pc=pc)
    session_manager.register(
        sid=sid,
        avatar_id=aid,
        model=mdl,
        voice=resolved_voice,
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
