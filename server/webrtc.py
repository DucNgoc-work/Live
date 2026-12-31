import asyncio
import json
import os
import time
import uuid
from typing import Any, Callable, Dict, Optional

from config import CONFIG
from server.admin_db import list_avatars as db_list_avatars
from server.rtc_manager import rtc_manager
from server.session_manager import session_manager
from streamout.webrtc import AvatarVideoTrack, AvatarAudioTrack, HAS_WEBRTC_MEDIA
from utils.logger import get_logger

logger = get_logger("WebRTC")

try:
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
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


def _patch_aiortc_bitrate():
    """Nâng bitrate mặc định của H264/VP8 trong aiortc (mặc định chỉ 1 Mbps / 500 kbps gây bệt vùng miệng)."""
    if not HAS_AIORTC:
        return
    try:
        from aiortc.codecs import h264, vpx

        target_bps = int((CONFIG.get("webrtc") or {}).get("video_bitrate_bps", 4500000) or 4500000)
        target_bps = max(1_000_000, min(8_000_000, target_bps))
        min_bps = max(1_500_000, target_bps // 2)
        max_bps = max(6_000_000, target_bps)
        for mod in (h264, vpx):
            mod.DEFAULT_BITRATE = target_bps
            mod.MIN_BITRATE = min_bps
            mod.MAX_BITRATE = max_bps
        logger.info(
            f"Đã nâng bitrate video WebRTC (H264/VP8): default={target_bps} bps, min={min_bps} bps, max={max_bps} bps"
        )
    except Exception as exc:
        logger.warning(f"Không nâng được bitrate video WebRTC: {exc}")


_patch_aiortc_bitrate()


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
    try:
        voices_path = os.path.join("data", "avatar_voices.json")
        if os.path.isfile(voices_path):
            with open(voices_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entry = data.get(avatar_id) if isinstance(data, dict) else None
            if isinstance(entry, dict) and entry.get("model"):
                return str(entry["model"]).strip().lower()
    except Exception:
        pass
    return (CONFIG.get("avatar", {}).get("model") or "wav2lip").strip().lower()


async def _release_session_avatar(sid: str):
    """Đóng kết nối và trả VRAM của phiên, giữ lại thông tin phiên."""
    sess = session_manager.get(sid)
    if sess is None:
        return
    track, sess["video_track"], sess["pc"] = sess.get("video_track"), None, None
    if sess.get("audio_track") is not None:
        sess["audio_track"].attach_video_track(None)
    await rtc_manager.remove(sid, remove_session=False)
    if track is not None and hasattr(track, "release"):
        await asyncio.to_thread(track.release)
        logger.info(f"[{sid}] Đã giải phóng model {sess.get('model')} khỏi GPU")


async def _release_unused(previous_sid: str, avatar_id: str, model: str):
    """Hủy phiên mà trình duyệt đang thay thế và các phiên không còn ai xem, trước khi nạp model mới.
    Trả về nhân vật đã nạp sẵn nếu một trong các phiên đó dùng đúng nhân vật + model đang cần."""
    reusable = None
    for sess in session_manager.list_sessions():
        track = sess.get("video_track")
        if track is None:
            continue
        pc = sess.get("pc")
        closed = pc is None or getattr(pc, "connectionState", "") in ("closed", "failed")
        idle = time.time() - getattr(track, "last_used_ts", 0.0) > 1.5  # /video_feed lấy khung liên tục
        if sess["sid"] != previous_sid and not (closed and idle):
            continue
        if reusable is None and track.model_ready and (sess.get("avatar_id"), sess.get("model")) == (avatar_id, model):
            reusable = await asyncio.to_thread(track.detach_avatar)
            if reusable is not None:
                try:
                    reusable.reset_state()
                    if hasattr(reusable, "_region_cache"):
                        reusable._region_cache.clear()
                except Exception:
                    pass
        await _release_session_avatar(sess["sid"])
    return reusable


class ClientGone(Exception):
    """Trình duyệt đã bỏ yêu cầu kết nối này (Tắt Live, bấm Kết nối lại hoặc đóng trang)."""


async def _close_if_not_connected(sid: str, pc: Any, delay: float = 25.0):
    """PeerConnection bị trình duyệt bỏ giữa chừng không tự đóng, phải dọn để khỏi giữ GPU."""
    await asyncio.sleep(delay)
    if pc.connectionState in ("new", "connecting"):
        logger.warning(f"[{sid}] WebRTC không kết nối được sau {delay:.0f} giây -> hủy phiên treo")
        await pc.close()


async def _release_if_abandoned(sid: str, track: Any, delay: float = 60.0):
    """Sau khi mất kết nối: chờ xem trình duyệt có chuyển sang /video_feed không rồi mới trả VRAM."""
    await asyncio.sleep(delay)
    sess = session_manager.get(sid)
    if sess is None:
        await asyncio.to_thread(track.release)
    elif sess.get("video_track") is track and sess.get("pc") is None:
        if time.time() - track.last_used_ts > 10.0:
            await _release_session_avatar(sid)
        else:
            _spawn(_release_if_abandoned(sid, track, delay))


_background: set = set()
_load_lock = asyncio.Lock()


def _spawn(coro):
    task = asyncio.ensure_future(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)


async def handle_offer(
    sdp: str,
    sdp_type: str,
    avatar_id: Optional[str] = None,
    model: Optional[str] = None,
    voice: str = "vi-VN-HoaiMyNeural",
    session_id: Optional[str] = None,
    previous_session_id: Optional[str] = None,
    is_gone: Callable[[], bool] = lambda: False,
    local_client: bool = False,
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
    # Mỗi lần chỉ nạp một model, và luôn bỏ model cũ TRƯỚC khi nạp model mới để không tràn VRAM
    async with _load_lock:
        # Bấm nhiều lần thì các yêu cầu xếp hàng ở đây: chỉ nạp model cho yêu cầu còn người chờ
        if is_gone():
            raise ClientGone()
        reused = await _release_unused((previous_session_id or sid).strip(), aid, mdl)
        video_track = await asyncio.to_thread(
            AvatarVideoTrack, video_path, audio_track, aid, mdl, fps, reused
        )
        if is_gone():
            # Đăng ký như phiên đã đóng để lần bấm kế tiếp dùng lại ngay model vừa nạp
            session_manager.register(sid=sid, avatar_id=aid, model=mdl, video_track=video_track, audio_track=audio_track)
            _spawn(_release_if_abandoned(sid, video_track))
            raise ClientGone()
    warning = "" if video_track.model_ready else _missing_model_message(aid, mdl)
    if warning:
        logger.warning(warning)
    _av = getattr(video_track, "avatar", None)
    _weight = getattr(_av, "checkpoint_path", getattr(_av, "model_path", mdl))
    _device = getattr(_av, "device", "unknown")
    logger.info(
        f"[MODEL_SWITCH] requested={model or mdl} actual={mdl} ready={video_track.model_ready} "
        f"weight={_weight} device={_device} sid={sid} avatar={aid}"
    )
    answer_sdp = sdp

    if HAS_AIORTC and HAS_WEBRTC_MEDIA:
        # Mặc định aiortc hỏi máy chủ STUN của Google và có thể chờ tới 5 giây; cùng máy/cùng mạng LAN thì không cần
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[])) if local_client else RTCPeerConnection()

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info(f"[{sid}] Trạng thái WebRTC: {pc.connectionState}")
            if pc.connectionState in ("failed", "closed"):
                await rtc_manager.remove(sid, remove_session=False)
                sess = session_manager.get(sid)
                if sess is not None:
                    sess["pc"] = None
                _spawn(_release_if_abandoned(sid, video_track))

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

    if pc is not None:
        _spawn(_close_if_not_connected(sid, pc))
    logger.info(f"WebRTC ready: sid={sid}, avatar={aid}, model={mdl}, aiortc={HAS_AIORTC}")
    return {
        "sdp": answer_sdp,
        "type": "answer",
        "sessionid": sid,
        "session_id": sid,
        "avatar_id": aid,
        "model": mdl,
        "model_ready": video_track.model_ready,
        "warning": warning,
    }


def _missing_model_message(avatar_id: str, model: str) -> str:
    if model == "ultralight":
        return (
            f"Nhân vật '{avatar_id}' chưa có trọng số Ultralight, đang dùng chuyển động miệng đơn giản. "
            f"Tạo bằng lệnh: python train_ultralight.py {avatar_id}"
        )
    return f"Model {model} chưa nạp được (thiếu trọng số trong thư mục models), đang dùng chuyển động miệng đơn giản."


async def cleanup_pcs():
    await rtc_manager.close_all()
    session_manager.clear()
    logger.info("Đã dọn dẹp toàn bộ phiên WebRTC.")
