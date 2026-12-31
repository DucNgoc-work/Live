
_PENDING_AUDIO = {}
_LIVESTREAM_SCRIPTS = {}
_TTS_CACHE = {}

from server.avatar_preview import register_avatar_preview_routes
import hashlib
import ipaddress
import os
import time as _time
import urllib.parse
import uuid
import aiohttp
from aiohttp import web
from config import CONFIG
from registry import TTS_REGISTRY
import tts  # noqa: F401 - đăng ký edge, xtts, sovits
from llm import LLMClient
from server.webrtc import handle_offer, ClientGone
from server.session_manager import session_manager
from server.admin_db import admin_db
from server.asr_server import setup_asr_routes
from server.avatar_routes import setup_avatar_routes
from server.livestream_store import (
    get_livestream_config,
    save_livestream_config,
    list_products,
    get_pinned_product,
    add_product,
    pin_product,
    delete_product,
    generate_sales_reply,
)
from streamout.rtmp import rtmp_streamer
from streamout.virtualcam import virtualcam_streamer
from utils.audio import decode_bytes_to_pcm16, extract_ref_wav_from_video, pcm16_to_wav_bytes
from utils.logger import get_logger

logger = get_logger("Routes")

tts_engine_name = CONFIG.get("tts", {}).get("engine", "edge")
tts_voice = CONFIG.get("tts", {}).get("voice", "vi-VN-HoaiMyNeural")
edge_fallback_engine = TTS_REGISTRY.get("edge")(voice="vi-VN-HoaiMyNeural")
try:
    tts_cls = TTS_REGISTRY.get(tts_engine_name)
except KeyError:
    tts_cls = TTS_REGISTRY.get("edge")
if tts_cls.__name__ == "EdgeTTS" and (not tts_voice or tts_voice.endswith(".wav") or "/" in tts_voice or "\\" in tts_voice):
    tts_voice = "vi-VN-HoaiMyNeural"
tts_engine = tts_cls(voice=tts_voice)
llm_client = LLMClient()


def _resolve_avatar_ref_wav(avatar_id: str, voice: str = "") -> str:
    v = (voice or "").strip()
    if v and v.lower().endswith(".wav") and os.path.isfile(v):
        return v
    if avatar_id:
        ref = os.path.join("data", "avatars", avatar_id, "ref.wav")
        if os.path.isfile(ref):
            return ref
        vid = os.path.join("data", "avatars", avatar_id, "source.mp4")
        if os.path.isfile(vid) and extract_ref_wav_from_video(vid, ref):
            return ref
    return ""


async def _synthesize_google_tts_mp3(text: str, lang: str = "vi") -> bytes:
    """Kênh dự phòng ổn định khi EdgeTTS bị giới hạn tốc độ hoặc rớt WebSocket."""
    from auto_tts_lang import detect_lang

    tl = lang if lang in ("vi", "en", "zh") else detect_lang(text)
    if tl == "zh":
        tl = "zh-CN"

    # Cắt câu tối đa ~180 ký tự theo chuẩn endpoint Google TTS
    parts = []
    buf = ""
    for word in text.split():
        if len(buf) + len(word) + 1 > 175 and buf:
            parts.append(buf.strip())
            buf = word
        else:
            buf = (buf + " " + word).strip()
    if buf:
        parts.append(buf)

    out = bytearray()
    timeout = aiohttp.ClientTimeout(total=12)
    headers = {"User-Agent": "Mozilla/5.0"}
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
        for seg in parts:
            q = urllib.parse.quote(seg)
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl={tl}&q={q}"
            async with session.get(url) as resp:
                if resp.status == 200:
                    out.extend(await resp.read())
    return bytes(out)


async def _synthesize_edge_mp3(text: str, avatar_id: str = "", voice: str = "", lang: str = "auto") -> bytes:
    from auto_tts_lang import get_voice_for_text, split_text_by_lang, VOICE_MAP

    avatar_voices = _load_avatar_voices_map().get(avatar_id, {}) if avatar_id else {}
    explicit_edge_voice = voice if (voice and "Neural" in voice) else ""
    segments = split_text_by_lang(text) or [(lang if lang in VOICE_MAP else "vi", text)]

    def _pick_avatar_edge_voice(target_lang: str) -> str:
        fb = avatar_voices.get(f"fallback_{target_lang}", "")
        if fb and "Neural" in str(fb):
            return str(fb)
        val = avatar_voices.get(target_lang, "")
        if val and "Neural" in str(val):
            return str(val)
        return ""

    async def _run(force_voice: str = "") -> bytes:
        buf = bytearray()
        for seg_lang, seg_txt in segments:
            if not seg_txt.strip():
                continue
            target_lang = lang if lang != "auto" else seg_lang
            use_voice = (
                force_voice
                or (explicit_edge_voice if (explicit_edge_voice and len(segments) == 1) else "")
                or _pick_avatar_edge_voice(target_lang)
                or get_voice_for_text(seg_txt, target_lang)
            )
            comm = edge_tts.Communicate(seg_txt, use_voice)
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk.get("data", b""))
        return bytes(buf)

    data = b""
    last_err = None
    for attempt in range(2):
        try:
            fallback_v = "" if attempt == 0 else "vi-VN-HoaiMyNeural"
            data = await _asyncio.wait_for(_run(force_voice=fallback_v), timeout=10.0)
            if data:
                return data
        except Exception as exc:
            last_err = exc
            await _asyncio.sleep(0.3)

    # Dự phòng Google TTS tiếng Việt để Livestream 24/7 không bao giờ bị ngắt
    try:
        g_data = await _synthesize_google_tts_mp3(text, lang=lang)
        if g_data:
            logger.info(f"EdgeTTS bận -> đã tự chuyển mượt sang Google TTS ({len(g_data)} bytes).")
            return g_data
    except Exception as g_exc:
        logger.warning(f"Google TTS dự phòng lỗi: {g_exc}")

    if last_err is not None:
        raise last_err
    return data


def _tts_disk_cache_path(cache_key: tuple, ext: str) -> str:
    os.makedirs("data/tts_cache", exist_ok=True)
    digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()
    return os.path.join("data", "tts_cache", f"{digest}.{ext}")


async def _synthesize_for_avatar(
    text: str,
    avatar_id: str = "",
    voice: str = "",
    lang: str = "auto",
) -> tuple[bytes, str, str]:
    """
    Tổng hợp giọng nói mặc định CLONE từ chính ref.wav của nhân vật trên GPU (VieNeu-TTS / XTTS_URL / SOVITS_URL).
    Không tự fallback sang EdgeTTS nếu tệp ref.wav tồn tại; chỉ dùng EdgeTTS khi nhân vật không có ref.wav.
    Trả về: (audio_bytes, content_type, engine_used)
    """
    ref_wav = _resolve_avatar_ref_wav(avatar_id, voice)
    xtts_url = os.getenv("XTTS_URL", "").strip()
    sovits_url = os.getenv("SOVITS_URL", "").strip()
    ref_sig = ""
    if ref_wav and os.path.isfile(ref_wav):
        st = os.stat(ref_wav)
        ref_sig = f"{os.path.abspath(ref_wav)}|{int(st.st_mtime)}|{int(st.st_size)}"
    cache_key = (avatar_id, ref_sig or voice, lang, text, xtts_url, sovits_url)
    cached = _TTS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Nếu nhân vật có ref.wav -> bắt buộc dùng giọng clone (không âm thầm rơi về EdgeTTS)
    if ref_wav and os.path.isfile(ref_wav):
        dp_wav = _tts_disk_cache_path(cache_key, "wav")
        if os.path.isfile(dp_wav) and os.path.getsize(dp_wav) > 256:
            with open(dp_wav, "rb") as f:
                raw = f.read()
            eng = "sovits" if sovits_url else "xtts"
            res = (raw, "audio/wav", eng)
            _TTS_CACHE[cache_key] = res
            return res

        if sovits_url:
            try:
                sovits_client = TTS_REGISTRY.get("sovits")(server_url=sovits_url, ref_audio_path=ref_wav)
                wav_bytes = await sovits_client.synthesize_bytes(text, voice=ref_wav)
                if not wav_bytes:
                    raise RuntimeError("SoVITS trả về âm thanh rỗng.")
                res = (wav_bytes, "audio/wav", "sovits")
            except Exception as exc:
                logger.error(f"SoVITS ({sovits_url}) lỗi khi clone '{avatar_id}': {exc}")
                raise RuntimeError(f"Lỗi clone giọng SoVITS cho '{avatar_id}': {exc}") from exc
        else:
            try:
                xtts_client = TTS_REGISTRY.get("xtts")(server_url=xtts_url or None, speaker_wav=ref_wav)
                wav_bytes = await xtts_client.synthesize_bytes(text, voice=ref_wav)
                if not wav_bytes:
                    raise RuntimeError("XTTS/VieNeu trả về âm thanh rỗng.")
                res = (wav_bytes, "audio/wav", "xtts")
            except Exception as exc:
                logger.error(f"Clone giọng từ '{ref_wav}' thất bại cho '{avatar_id}': {exc}")
                mp3_bytes = await _synthesize_edge_mp3(text, avatar_id=avatar_id, voice=voice, lang=lang)
                if mp3_bytes:
                    logger.warning(
                        f"Đã fallback sang EdgeTTS cho '{avatar_id}' để không mất tiếng do lỗi clone giọng."
                    )
                    return (mp3_bytes, "audio/mpeg", "edge_fallback")
                raise RuntimeError(f"Lỗi clone giọng cho '{avatar_id}': {exc}") from exc

        if len(_TTS_CACHE) > 128:
            _TTS_CACHE.clear()
        _TTS_CACHE[cache_key] = res
        try:
            with open(dp_wav, "wb") as f:
                f.write(res[0])
        except Exception:
            pass
        return res

    # Chỉ dùng EdgeTTS dự phòng khi nhân vật KHÔNG có tệp ref.wav
    dp_mp3 = _tts_disk_cache_path(cache_key, "mp3")
    if os.path.isfile(dp_mp3) and os.path.getsize(dp_mp3) > 256:
        with open(dp_mp3, "rb") as f:
            raw = f.read()
        res = (raw, "audio/mpeg", "edge")
        _TTS_CACHE[cache_key] = res
        return res

    mp3_bytes = await _synthesize_edge_mp3(text, avatar_id=avatar_id, voice=voice, lang=lang)
    res = (mp3_bytes, "audio/mpeg", "edge")
    if mp3_bytes:
        if len(_TTS_CACHE) > 128:
            _TTS_CACHE.clear()
        _TTS_CACHE[cache_key] = res
        try:
            with open(dp_mp3, "wb") as f:
                f.write(mp3_bytes)
        except Exception:
            pass
    return res


NO_STORE_HEADERS = {"Cache-Control": "no-store"}


async def index(request):
    return web.FileResponse("web/index.html", headers=NO_STORE_HEADERS)


async def avatars_page(request):
    return web.FileResponse("web/avatars.html", headers=NO_STORE_HEADERS)


async def admin_page(request):
    return web.FileResponse("web/admin.html", headers=NO_STORE_HEADERS)


async def dashboard_page(request):
    return web.FileResponse("web/dashboard.html", headers=NO_STORE_HEADERS)


async def tts_page(request):
    return web.FileResponse("web/tts/index.html", headers=NO_STORE_HEADERS)


async def virtualcam_page(request):
    return web.FileResponse("web/virtualcam.html", headers=NO_STORE_HEADERS)


def _is_local_client(request) -> bool:
    if request.headers.get("X-Forwarded-For") or request.headers.get("CF-Connecting-IP"):
        return False  # đi qua proxy/tunnel nên địa chỉ nhìn thấy không phải của trình duyệt
    try:
        return ipaddress.ip_address(request.remote or "").is_private
    except ValueError:
        return False


async def offer(request):
    try:
        params = await request.json()
        answer = await handle_offer(
            params["sdp"],
            params["type"],
            avatar_id=params.get("avatar_id"),
            model=params.get("model"),
            voice=params.get("voice") or tts_voice,
            session_id=params.get("sessionid"),
            previous_session_id=params.get("previous_sessionid"),
            local_client=_is_local_client(request),
            is_gone=lambda: request.transport is None or request.transport.is_closing(),
        )
        if isinstance(answer, dict):
            sid = (
                answer.get("sessionid")
                or answer.get("session_id")
                or answer.get("sid")
                or params.get("sessionid")
                or uuid.uuid4().hex[:8]
            )
            answer["sessionid"] = sid
        return web.json_response(answer)
    except ClientGone:
        logger.info("Bỏ qua yêu cầu /offer cũ vì trình duyệt đã hủy")
        return web.json_response({"error": "Yêu cầu đã bị hủy"}, status=409)
    except FileNotFoundError as exc:
        logger.error(f"Thiếu file video avatar: {exc}")
        return web.json_response({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Lỗi xử lý /offer")
        return web.json_response({"error": str(exc)}, status=500)


async def human(request):
    params = await request.json()
    session_id = params.get("sessionid")
    text = (params.get("text") or "").strip()
    mode = params.get("type", "echo")

    session = session_manager.get(session_id)
    if not session:
        return web.json_response({"error": "Chưa kết nối WebRTC"}, status=400)
    if not text:
        return web.json_response({"error": "Thiếu nội dung"}, status=400)

    if params.get("interrupt") and session.get("audio_track"):
        session["audio_track"].clear()
    # Người dùng ngắt lời / Tắt Live trong lúc đang tạo giọng thì câu này không được phát nữa
    speech_seq = session.get("speech_seq", 0)

    system_prompt = (params.get("system_prompt") or "").strip()
    reply = await llm_client.chat(text, system_prompt=system_prompt) if mode == "chat" else text
    avatar_id = (params.get("avatar_id") or session.get("avatar_id") or "").strip()
    voice = (params.get("voice") or session.get("voice") or "").strip()
    requested_model = str(params.get("model") or "").strip().lower()
    actual_model = str(session.get("model") or "").strip().lower()
    vt = session.get("video_track")
    av = getattr(vt, "avatar", None)
    model_ready = bool(vt and getattr(vt, "model_ready", False))
    weight_info = str(getattr(av, "checkpoint_path", getattr(av, "model_path", actual_model)))
    device_info = str(getattr(av, "device", "unknown"))
    model_warning = ""
    if requested_model and actual_model and requested_model != actual_model:
        model_warning = (
            f"Phiên đang chạy '{actual_model}' nhưng bạn chọn '{requested_model}' — hãy đợi chuyển model hoàn tất hoặc bấm Kết nối lại."
        )
        logger.warning(
            f"[MODEL_SWITCH] requested={requested_model} actual={actual_model} ready={model_ready} "
            f"weight={weight_info} device={device_info} sid={session_id}"
        )
    elif not model_ready:
        model_warning = f"Model '{actual_model}' chưa sẵn sàng (thiếu trọng số) -> đang dùng chế độ dự phòng."
        logger.warning(
            f"[MODEL_SWITCH] requested={requested_model or actual_model} actual={actual_model} ready=False "
            f"weight={weight_info} device={device_info} sid={session_id}"
        )

    try:
        audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
            reply,
            avatar_id=avatar_id,
            voice=voice,
        )
    except Exception as exc:
        logger.error(f"[{session_id}] Lỗi tổng hợp TTS cho '{avatar_id}': {exc}")
        return web.json_response({"error": str(exc)}, status=500)
    pcm = decode_bytes_to_pcm16(audio_bytes, target_rate=48000) if audio_bytes else await edge_fallback_engine.synthesize_pcm(reply)
    if session.get("speech_seq", 0) != speech_seq:
        return web.json_response({"status": "interrupted", "sessionid": session_id, "reply": reply})
    defer_play = bool(params.get("defer_play", False))
    video_track = session.get("video_track")
    if video_track is not None and hasattr(video_track, "set_utterance_audiotype"):
        default_at = int(session.get("audiotype", 1))
        video_track.set_utterance_audiotype(_detect_expressive_audiotype(reply, default_at))
    audio_track = session.get("audio_track")
    if audio_track is not None and hasattr(audio_track, "put_pcm") and len(pcm):
        audio_track.clear()
        if not defer_play:
            audio_track.put_pcm(pcm)

    audio_url = ""
    if audio_bytes:
        _PENDING_AUDIO[session_id] = {
            "bytes": audio_bytes,
            "content_type": content_type,
            "pcm": pcm,
        }
        audio_url = f"/api/session_audio/{session_id}?t={int(_time.time() * 1000)}"

    hist = session.setdefault("history", [])
    if mode == "chat":
        hist.append({"role": "user", "content": text})
        hist.append({"role": "assistant", "content": reply})
    if hasattr(admin_db, "add_log"):
        try:
            admin_db.add_log(session_id, mode, text, reply)
        except Exception:
            pass
    return web.json_response({
        "status": "ok",
        "sessionid": session_id,
        "reply": reply,
        "tts_engine": used_engine,
        "audio_url": audio_url,
        "has_ref_audio": bool(_resolve_avatar_ref_wav(avatar_id, voice)),
        "actual_model": actual_model,
        "model_ready": model_ready,
        "model_warning": model_warning,
    })


async def interrupt_talk(request):
    params = await request.json()
    session = session_manager.get(params.get("sessionid"))
    if session:
        session["speech_seq"] = session.get("speech_seq", 0) + 1
        if session.get("audio_track") and hasattr(session["audio_track"], "clear"):
            session["audio_track"].clear()
    return web.json_response({"status": "interrupted"})


async def humanaudio(request):
    session_id = ""
    avatar_id = ""
    use_ref = False
    defer_play = False
    audio_data = b""
    filename = ""

    ctype = (request.content_type or "").lower()
    if "application/json" in ctype:
        body = await request.json()
        session_id = str(body.get("sessionid") or "").strip()
        avatar_id = str(body.get("avatar_id") or "").strip()
        use_ref = bool(body.get("use_ref", True))
        defer_play = bool(body.get("defer_play", False))
    else:
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "sessionid":
                session_id = (await part.text()).strip()
            elif part.name == "avatar_id":
                avatar_id = (await part.text()).strip()
            elif part.name == "use_ref":
                use_ref = (await part.text()).strip().lower() in ("1", "true", "yes")
            elif part.name == "defer_play":
                defer_play = (await part.text()).strip().lower() in ("1", "true", "yes")
            elif part.name in ("file", "audio"):
                filename = part.filename or "upload.wav"
                audio_data = await part.read(decode=False)

    session = session_manager.get(session_id)
    if not session:
        return web.json_response({"error": "Chưa kết nối WebRTC"}, status=400)

    aid = avatar_id or session.get("avatar_id") or ""
    if use_ref and not audio_data:
        ref_path = _resolve_avatar_ref_wav(aid)
        if not ref_path or not os.path.isfile(ref_path):
            return web.json_response(
                {"error": f"Nhân vật '{aid}' chưa có âm thanh gốc (ref.wav) trong video."},
                status=404,
            )
        with open(ref_path, "rb") as f:
            audio_data = f.read()
        filename = os.path.basename(ref_path)

    if not audio_data:
        return web.json_response({"error": "Thiếu tệp âm thanh."}, status=400)

    pcm = await _asyncio.to_thread(decode_bytes_to_pcm16, audio_data, 48000)
    if pcm.size == 0:
        return web.json_response(
            {"error": "Không giải mã được tệp âm thanh (hỗ trợ .wav, .mp3, .m4a, .ogg, .mp4)."},
            status=400,
        )

    audio_track = session.get("audio_track")
    if audio_track is not None and hasattr(audio_track, "put_pcm"):
        audio_track.clear()
        if not defer_play:
            audio_track.put_pcm(pcm)

    wav_out = pcm16_to_wav_bytes(pcm, sample_rate=48000)
    _PENDING_AUDIO[session_id] = {
        "bytes": wav_out,
        "content_type": "audio/wav",
        "pcm": pcm,
    }
    duration_sec = round(pcm.size / 48000.0, 2)
    audio_url = f"/api/session_audio/{session_id}?t={int(_time.time() * 1000)}"

    logger.info(f"[{session_id}] Sẵn sàng âm thanh trực tiếp ({filename}, {duration_sec}s, defer={defer_play}) cho avatar '{aid}'")
    return web.json_response({
        "status": "ok",
        "sessionid": session_id,
        "avatar_id": aid,
        "filename": filename,
        "bytes": len(audio_data),
        "duration_sec": duration_sec,
        "audio_url": audio_url,
    })


async def api_session_audio(request):
    sid = request.match_info.get("session_id", "").strip()
    item = _PENDING_AUDIO.get(sid)
    if not item:
        return web.json_response({"error": "Không có âm thanh phiên hiện tại."}, status=404)
    if isinstance(item, dict):
        data = item["bytes"]
        content_type = item["content_type"]
    else:
        data, content_type = item
    return web.Response(
        body=data,
        content_type=content_type,
        headers={"Cache-Control": "no-store"},
    )


async def api_session_audio_sync(request):
    """Đồng bộ phát/tạm dừng/phát lại/hiệu chỉnh đồng hồ giữa thẻ <audio> trình duyệt và luồng nhép môi Wav2Lip."""
    sid = request.match_info.get("session_id", "").strip()
    session = session_manager.get(sid)
    if not session:
        return web.json_response({"error": "Không tìm thấy phiên."}, status=404)

    body = await request.json() if request.can_read_body else {}
    action = str(body.get("action") or "play").strip().lower()
    try:
        offset_sec = max(0.0, float(body.get("offset_sec") or 0.0))
    except (TypeError, ValueError):
        offset_sec = 0.0
    try:
        playback_rate = max(0.25, min(3.0, float(body.get("playback_rate") or 1.0)))
    except (TypeError, ValueError):
        playback_rate = 1.0

    audio_track = session.get("audio_track")
    if audio_track is None or not hasattr(audio_track, "put_pcm"):
        return web.json_response({"status": "ok", "synced": False})

    if action == "tick":
        if hasattr(audio_track, "sync_clock"):
            audio_track.sync_clock(offset_sec, playback_rate=playback_rate)
        return web.json_response({"status": "ok", "action": "tick", "synced": True})

    audio_track.clear()
    if action in ("pause", "stop", "ended"):
        if hasattr(audio_track, "stop_clock_playback"):
            audio_track.stop_clock_playback()
        return web.json_response({"status": "ok", "action": action, "synced": True})

    item = _PENDING_AUDIO.get(sid)
    pcm = item.get("pcm") if isinstance(item, dict) else None
    if pcm is not None and len(pcm) > 0:
        if hasattr(audio_track, "start_clock_playback"):
            audio_track.start_clock_playback(pcm, offset_sec=offset_sec, playback_rate=playback_rate)
        else:
            start_sample = int(offset_sec * 48000)
            if start_sample >= len(pcm):
                start_sample = 0
            audio_track.put_pcm(pcm[start_sample:])
        remaining = max(0.0, (len(pcm) / 48000.0) - offset_sec)
        return web.json_response({
            "status": "ok",
            "action": "play",
            "offset_sec": round(offset_sec, 3),
            "remaining_sec": round(remaining, 2),
            "playback_rate": playback_rate,
            "synced": True,
        })

    return web.json_response({"status": "ok", "synced": False})


async def api_detach_webrtc(request):
    """Đóng PeerConnection nền khi chuyển sang /video_feed nhưng GIỮ NGUYÊN phiên trong session_manager."""
    from server.rtc_manager import rtc_manager

    sid = request.match_info.get("session_id", "").strip()
    session = session_manager.get(sid)
    if not session:
        return web.json_response({"status": "ok", "detached": False})
    session["pc"] = None
    audio_track = session.get("audio_track")
    if audio_track is not None:
        audio_track._last_recv_ts = 0.0
    await rtc_manager.remove(sid, remove_session=False)
    logger.info(f"[{sid}] Đã tách kết nối WebRTC nền -> giữ phiên dùng /video_feed đồng bộ 1 luồng.")
    return web.json_response({"status": "ok", "detached": True, "session_alive": session_manager.get(sid) is not None})


async def api_session_speech(request):
    """GET: trạng thái câu nói. POST {action: pause|resume|stop}: điều khiển tiếng và hình cùng lúc."""
    session = session_manager.get(request.match_info.get("session_id", "").strip())
    track = session.get("audio_track") if session else None
    if track is None or not hasattr(track, "speech_state"):
        return web.json_response({"state": "idle", "position": 0, "duration": 0, "session_alive": bool(session)})
    if request.method == "POST":
        body = await request.json() if request.can_read_body else {}
        action = str(body.get("action") or "")
        if action in ("pause", "resume"):
            track.set_paused(action == "pause")
        elif action == "stop":
            session["speech_seq"] = session.get("speech_seq", 0) + 1
            track.clear()
        else:
            return web.json_response({"error": "action phải là pause, resume hoặc stop"}, status=400)
    return web.json_response({**track.speech_state(), "session_alive": True})


async def record_video(request):
    params = await request.json() if request.can_read_body else {}
    return web.json_response({"status": "ok", "action": params.get("action", "toggle")})


_EXPRESSIVE_KEYWORDS = (
    "tuyệt vời", "chúc mừng", "ưu đãi", "giảm giá", "siêu", "hot", "cảm ơn", "hào hứng",
)


def _detect_expressive_audiotype(text: str, default_at: int = 1) -> int:
    """Trả mức 2 (hào hứng) khi câu có dấu '!' hoặc từ khóa cảm xúc, giữ mức 0 nếu người dùng đặt nghỉ."""
    if int(default_at) == 0:
        return 0
    low = (text or "").lower()
    if "!" in low or any(kw in low for kw in _EXPRESSIVE_KEYWORDS):
        return 2
    return max(0, min(2, int(default_at)))


async def set_audiotype(request):
    params = await request.json() if request.can_read_body else {}
    sid = str(params.get("sessionid") or "").strip()
    try:
        audiotype = max(0, min(2, int(params.get("audiotype", 1))))
    except Exception:
        audiotype = 1
    session = session_manager.get(sid) if sid else None
    if session is not None:
        session["audiotype"] = audiotype
        video_track = session.get("video_track")
        if video_track is not None and hasattr(video_track, "set_audiotype"):
            video_track.set_audiotype(audiotype)
    return web.json_response({"status": "ok", "audiotype": audiotype})


async def rtmp_start(request):
    params = await request.json() if request.can_read_body else {}
    return web.json_response(rtmp_streamer.start(params.get("url", ""), params.get("sessionid", "")))


async def rtmp_stop(request):
    return web.json_response(rtmp_streamer.stop())


async def virtualcam_start(request):
    params = await request.json() if request.can_read_body else {}
    return web.json_response(virtualcam_streamer.start(params.get("device", "OBS Virtual Camera"), params.get("sessionid", "")))


async def virtualcam_stop(request):
    return web.json_response(virtualcam_streamer.stop())



import asyncio
import glob
import os
import cv2
import edge_tts

import asyncio as _asyncio
import cv2 as _cv2
import edge_tts as _edge_tts

async def video_feed(request):
    sid = (request.query.get("sessionid") or "").strip()
    avatar_id = (request.query.get("avatar_id") or "chinh").strip()
    raw_model = (request.query.get("model") or "").strip().lower()
    session = session_manager.get(sid) if sid else None
    vtrack = session.get("video_track") if session else None

    if vtrack is None:
        from streamout.webrtc import AvatarVideoTrack, AvatarAudioTrack
        from server.webrtc import _resolve_avatar_video, _resolve_avatar_model
        model = _resolve_avatar_model(avatar_id, raw_model)
        atrack = session.get("audio_track") if session else AvatarAudioTrack()
        from server.webrtc import _load_lock, _release_unused
        async with _load_lock:
            await _release_unused(sid)
            vtrack = await _asyncio.to_thread(
                AvatarVideoTrack, _resolve_avatar_video(avatar_id), atrack, avatar_id, model
            )
        if sid:
            session_manager.register(
                sid=sid,
                avatar_id=avatar_id,
                model=model,
                transport="mjpeg",
                video_track=vtrack,
                audio_track=atrack,
            )

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
        },
    )
    await resp.prepare(request)
    last_ts = _time.perf_counter()
    try:
        while True:
            t_start = _time.perf_counter()
            dt = max(0.02, min(0.16, t_start - last_ts))
            last_ts = t_start
            n_chunks = max(1, int(round(dt / 0.02)))
            frame = await _asyncio.to_thread(vtrack.next_synced_frame, True, n_chunks)
            mjpeg_q = max(60, min(100, int((CONFIG.get("webrtc") or {}).get("mjpeg_quality", 95) or 95)))
            ok, buf = _cv2.imencode(".jpg", frame, [int(_cv2.IMWRITE_JPEG_QUALITY), mjpeg_q])
            if ok:
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            render_dt = _time.perf_counter() - t_start
            await _asyncio.sleep(max(0.004, 0.04 - render_dt))
    except (_asyncio.CancelledError, ConnectionResetError):
        pass
    finally:
        if not sid:
            await _asyncio.to_thread(vtrack.release)
    return resp


async def api_tts_play(request):
    text = ""
    voice = ""
    lang = "auto"
    avatar_id = ""
    session_id = ""
    if request.method == "POST":
        try:
            body = await request.json()
            text = (body.get("text") or "").strip()
            voice = (body.get("voice") or "").strip()
            lang = (body.get("lang") or "auto").strip()
            avatar_id = (body.get("avatar_id") or "").strip()
            session_id = (body.get("sessionid") or body.get("session_id") or "").strip()
        except Exception:
            pass
    if not text:
        text = (request.query.get("text") or "").strip()
    if not voice:
        voice = (request.query.get("voice") or "").strip()
    if lang == "auto":
        lang = (request.query.get("lang") or "auto").strip()
    if not avatar_id:
        avatar_id = (request.query.get("avatar_id") or "").strip()
    if not session_id:
        session_id = (request.query.get("sessionid") or request.query.get("session_id") or "").strip()

    if not text:
        return web.json_response({"error": "Thiếu nội dung text"}, status=400)

    try:
        audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
            text,
            avatar_id=avatar_id,
            voice=voice,
            lang=lang,
        )
        if not audio_bytes:
            return web.json_response(
                {"error": "TTS trả về dữ liệu âm thanh rỗng (0 byte)."}, status=502
            )
        if session_id and session_manager.get(session_id) is not None:
            pcm = await _asyncio.to_thread(decode_bytes_to_pcm16, audio_bytes, 48000)
            _PENDING_AUDIO[session_id] = {
                "bytes": audio_bytes,
                "content_type": content_type,
                "pcm": pcm,
            }
        return web.Response(
            body=audio_bytes,
            content_type=content_type,
            headers={"Cache-Control": "no-store", "X-TTS-Engine": used_engine},
        )
    except Exception as exc:
        logger.warning(f"Lỗi /api/tts_play ({voice}): {exc}")
        return web.json_response(
            {"error": f"Lỗi tổng hợp giọng nói: {exc}"}, status=502
        )


async def api_script_start(request):
    """Bắt đầu kịch bản Livestream AI 24/7 cho phiên hiện tại và tổng hợp câu đầu tiên."""
    body = await request.json() if request.can_read_body else {}
    sid = str(body.get("sessionid") or "").strip()
    session = session_manager.get(sid)
    if not session:
        return web.json_response({"error": "Hãy bấm 'Bật Live' trước khi chạy kịch bản 24/7."}, status=400)

    raw_lines = body.get("lines") or []
    if isinstance(raw_lines, str):
        raw_lines = raw_lines.splitlines()
    lines = [str(x).strip() for x in raw_lines if str(x).strip()]
    if not lines:
        return web.json_response({"error": "Vui lòng nhập ít nhất 1 dòng kịch bản bán hàng."}, status=400)

    interval_sec = max(0.5, min(30.0, float(body.get("interval_sec") or 2.0)))
    loop = bool(body.get("loop", True))
    avatar_id = (body.get("avatar_id") or session.get("avatar_id") or "").strip()
    voice = (body.get("voice") or session.get("voice") or "").strip()

    state = {
        "sessionid": sid,
        "avatar_id": avatar_id,
        "voice": voice,
        "lines": lines,
        "interval_sec": interval_sec,
        "loop": loop,
        "index": 0,
        "running": True,
    }
    _LIVESTREAM_SCRIPTS[sid] = state
    return await _synthesize_script_line(state, 0)


async def _synthesize_script_line(state: dict, idx: int) -> web.Response:
    sid = state["sessionid"]
    lines = state["lines"]
    raw_text = lines[idx]
    cfg = get_livestream_config()
    prod = get_pinned_product() or {}
    ctx = {
        "shop_name": cfg.get("shop_name") or "Shop",
        "product_name": prod.get("name") or "sản phẩm trên live",
        "price": prod.get("price") or "giá ưu đãi",
        "voucher": cfg.get("voucher_value") or "ưu đãi hôm nay",
    }
    try:
        text = raw_text.format(**ctx)
    except Exception:
        text = raw_text
    audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
        text,
        avatar_id=state["avatar_id"],
        voice=state["voice"],
    )
    pcm = decode_bytes_to_pcm16(audio_bytes, target_rate=48000) if audio_bytes else await edge_fallback_engine.synthesize_pcm(text)
    audio_url = ""
    if audio_bytes:
        _PENDING_AUDIO[sid] = {
            "bytes": audio_bytes,
            "content_type": content_type,
            "pcm": pcm,
        }
        audio_url = f"/api/session_audio/{sid}?t={int(_time.time() * 1000)}"
    state["index"] = idx
    return web.json_response({
        "status": "ok",
        "running": state["running"],
        "index": idx,
        "total": len(lines),
        "text": text,
        "tts_engine": used_engine,
        "audio_url": audio_url,
        "interval_sec": state["interval_sec"],
    })


async def api_script_next(request):
    """Chuyển sang câu tiếp theo trong kịch bản Livestream 24/7 (tự lặp lại từ đầu nếu loop=True)."""
    body = await request.json() if request.can_read_body else {}
    sid = str(body.get("sessionid") or "").strip()
    state = _LIVESTREAM_SCRIPTS.get(sid)
    if not state or not state.get("running"):
        return web.json_response({"status": "stopped", "running": False})
    if not session_manager.get(sid):
        state["running"] = False
        return web.json_response({"status": "stopped", "running": False, "error": "Phiên đã kết thúc."})

    nxt = state["index"] + 1
    if nxt >= len(state["lines"]):
        if not state.get("loop", True):
            state["running"] = False
            return web.json_response({"status": "completed", "running": False})
        nxt = 0
    return await _synthesize_script_line(state, nxt)


async def api_script_stop(request):
    body = await request.json() if request.can_read_body else {}
    sid = str(body.get("sessionid") or "").strip()
    state = _LIVESTREAM_SCRIPTS.get(sid)
    if state:
        state["running"] = False
    session = session_manager.get(sid)
    if session and session.get("audio_track"):
        session["audio_track"].clear()
    return web.json_response({"status": "stopped", "running": False})


async def api_script_status(request):
    sid = (request.query.get("sessionid") or "").strip()
    state = _LIVESTREAM_SCRIPTS.get(sid)
    if not state:
        return web.json_response({"running": False, "index": 0, "total": 0})
    return web.json_response({
        "running": bool(state.get("running")),
        "index": state.get("index", 0),
        "total": len(state.get("lines") or []),
        "interval_sec": state.get("interval_sec", 2.0),
    })


async def api_livestream_get_config(request):
    return web.json_response({
        "config": get_livestream_config(),
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_save_config(request):
    body = await request.json() if request.can_read_body else {}
    if not isinstance(body, dict):
        return web.json_response({"error": "Dữ liệu cấu hình không hợp lệ."}, status=400)
    saved = save_livestream_config(body)
    return web.json_response({"status": "ok", "config": saved})


async def api_livestream_list_products(request):
    return web.json_response({
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_add_product(request):
    body = await request.json() if request.can_read_body else {}
    try:
        prod = add_product(
            name=body.get("name", ""),
            price=body.get("price", ""),
            original_price=body.get("original_price", ""),
            badge=body.get("badge", "Mall"),
            description=body.get("description", ""),
            pinned=bool(body.get("pinned", False)),
        )
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    return web.json_response({
        "status": "ok",
        "product": prod,
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_pin_product(request):
    try:
        pid = int(request.match_info.get("product_id", "0"))
    except ValueError:
        return web.json_response({"error": "ID sản phẩm không hợp lệ."}, status=400)
    prod = pin_product(pid)
    if not prod:
        return web.json_response({"error": "Không tìm thấy sản phẩm."}, status=404)
    return web.json_response({
        "status": "ok",
        "pinned_product": prod,
        "products": list_products(),
    })


async def api_livestream_delete_product(request):
    try:
        pid = int(request.match_info.get("product_id", "0"))
    except ValueError:
        return web.json_response({"error": "ID sản phẩm không hợp lệ."}, status=400)
    ok = delete_product(pid)
    if not ok:
        return web.json_response({"error": "Không tìm thấy sản phẩm."}, status=404)
    return web.json_response({
        "status": "ok",
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_comment(request):
    """Nhận bình luận khách hàng (từ giao diện hoặc webhook Shopee/TikTok) và tự động trả lời khớp khẩu hình."""
    body = await request.json() if request.can_read_body else {}
    comment = str(body.get("comment") or body.get("text") or "").strip()
    username = str(body.get("username") or "Khách Live").strip() or "Khách Live"
    sid = str(body.get("sessionid") or "").strip()
    defer_play = bool(body.get("defer_play", True))

    if not comment:
        return web.json_response({"error": "Thiếu nội dung bình luận."}, status=400)

    cfg = get_livestream_config()
    auto_reply = bool(body.get("auto_reply", cfg.get("auto_reply_enabled", True)))
    pinned = get_pinned_product()

    reply_text = ""
    reply_source = "disabled"
    used_engine = ""
    audio_url = ""

    if auto_reply:
        reply_text, reply_source = await generate_sales_reply(
            comment, username=username, llm_client=llm_client
        )

    session = session_manager.get(sid) if sid else None
    if auto_reply and reply_text and session is not None:
        avatar_id = (body.get("avatar_id") or session.get("avatar_id") or "").strip()
        voice = (body.get("voice") or session.get("voice") or "").strip()
        audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
            reply_text,
            avatar_id=avatar_id,
            voice=voice,
        )
        pcm = decode_bytes_to_pcm16(audio_bytes, target_rate=48000) if audio_bytes else await edge_fallback_engine.synthesize_pcm(reply_text)
        audio_track = session.get("audio_track")
        if audio_track is not None and hasattr(audio_track, "put_pcm") and len(pcm):
            audio_track.clear()
            if not defer_play:
                if session.get("pc") is None and hasattr(audio_track, "start_clock_playback"):
                    audio_track.start_clock_playback(pcm, offset_sec=0.0)
                else:
                    audio_track.put_pcm(pcm)
        if audio_bytes:
            _PENDING_AUDIO[sid] = {
                "bytes": audio_bytes,
                "content_type": content_type,
                "pcm": pcm,
            }
            audio_url = f"/api/session_audio/{sid}?t={int(_time.time() * 1000)}"

    if hasattr(admin_db, "add_log"):
        try:
            admin_db.add_log(sid or "live_comment", "comment", f"{username}: {comment}", reply_text)
        except Exception:
            pass

    return web.json_response({
        "status": "ok",
        "username": username,
        "comment": comment,
        "reply": reply_text,
        "reply_source": reply_source,
        "tts_engine": used_engine,
        "audio_url": audio_url,
        "pinned_product": pinned,
    })


def setup_routes(app: web.Application):
    register_avatar_preview_routes(app)
    app.router.add_get("/", index)
    app.router.add_get("/video_feed", video_feed)
    app.router.add_get("/api/tts_play", api_tts_play)
    app.router.add_post("/api/tts_play", api_tts_play)
    app.router.add_get("/api/session_audio/{session_id}", api_session_audio)
    app.router.add_post("/api/session_audio/{session_id}/sync", api_session_audio_sync)
    app.router.add_post("/api/session/{session_id}/detach_webrtc", api_detach_webrtc)
    app.router.add_get("/api/session/{session_id}/speech", api_session_speech)
    app.router.add_post("/api/session/{session_id}/speech", api_session_speech)
    app.router.add_post("/api/livestream/script/start", api_script_start)
    app.router.add_post("/api/livestream/script/next", api_script_next)
    app.router.add_post("/api/livestream/script/stop", api_script_stop)
    app.router.add_get("/api/livestream/script/status", api_script_status)
    app.router.add_get("/api/livestream/config", api_livestream_get_config)
    app.router.add_post("/api/livestream/config", api_livestream_save_config)
    app.router.add_get("/api/livestream/products", api_livestream_list_products)
    app.router.add_post("/api/livestream/products", api_livestream_add_product)
    app.router.add_post("/api/livestream/products/{product_id}/pin", api_livestream_pin_product)
    app.router.add_delete("/api/livestream/products/{product_id}", api_livestream_delete_product)
    app.router.add_post("/api/livestream/comment", api_livestream_comment)
    app.router.add_get('/index-en.html', lambda req: web.FileResponse('web/index-en.html', headers=NO_STORE_HEADERS))
    app.router.add_get('/en', lambda req: web.FileResponse('web/index-en.html', headers=NO_STORE_HEADERS))
    app.router.add_get("/dashboard", dashboard_page)
    app.router.add_get("/avatars", avatars_page)
    app.router.add_get("/admin", admin_page)
    app.router.add_get("/tts", tts_page)
    app.router.add_get("/tts/", tts_page)
    app.router.add_get("/tts/index.html", tts_page)
    app.router.add_get("/virtualcam.html", virtualcam_page)
    app.router.add_post("/offer", offer)
    app.router.add_post("/human", human)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/record", record_video)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/api/rtmp/start", rtmp_start_fixed)
    app.router.add_post("/api/rtmp/stop", rtmp_stop)
    app.router.add_post("/api/virtualcam/start", virtualcam_start_fixed)
    app.router.add_post("/api/virtualcam/stop", virtualcam_stop)
    setup_avatar_routes(app)
    setup_asr_routes(app)
    _register_extra_routes(app)
    app.router.add_static("/web/", path="web", name="web")


# === [AUTO-ENABLED FEATURES] ===
import json as _json
from pathlib import Path as _Path
from server.task_manager import task_manager as _task_manager


def _load_avatar_voices_map():
    vp = _Path("data/avatar_voices.json")
    if vp.is_file():
        try:
            return _json.loads(vp.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


async def api_sessions_list(request):
    items = []
    for s in session_manager.list_sessions():
        items.append({
            "sid": s.get("sid"),
            "sessionid": s.get("sessionid"),
            "avatar_id": s.get("avatar_id"),
            "model": s.get("model"),
            "voice": s.get("voice"),
            "transport": s.get("transport"),
            "muted": s.get("muted", False),
            "started_at": s.get("started_at"),
        })
    return web.json_response({"sessions": items, "count": len(items)})


async def api_tasks_list(request):
    tasks = _task_manager.get_all()
    return web.json_response({"tasks": tasks, "count": len(tasks)})


async def api_virtualcam_status(request):
    return web.json_response(virtualcam_streamer.get_status())


async def api_rtmp_status(request):
    return web.json_response(rtmp_streamer.get_status())


async def api_avatar_voices(request):
    return web.json_response({"voices": _load_avatar_voices_map()})


async def api_asr_transcribe(request):
    data = await request.json() if request.can_read_body else {}
    text = (data.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "Thiếu nội dung text"}, status=400)
    return web.json_response({"status": "ok", "text": text})


async def rtmp_start_fixed(request):
    params = await request.json() if request.can_read_body else {}
    url = (params.get("url") or params.get("rtmp_url") or "").strip()
    if url:
        rtmp_streamer.rtmp_url = url
    try:
        return web.json_response(rtmp_streamer.start())
    except Exception as exc:
        return web.json_response({"running": False, "error": str(exc)}, status=400)


async def virtualcam_start_fixed(request):
    params = await request.json() if request.can_read_body else {}
    if params.get("device"):
        virtualcam_streamer.device = params["device"]
    if params.get("backend"):
        virtualcam_streamer.backend = params["backend"]
    if params.get("width"):
        virtualcam_streamer.width = int(params["width"])
    if params.get("height"):
        virtualcam_streamer.height = int(params["height"])
    if params.get("fps"):
        virtualcam_streamer.fps = int(params["fps"])
    if "mirror" in params:
        virtualcam_streamer.mirror = bool(params["mirror"])
    try:
        return web.json_response(virtualcam_streamer.start())
    except Exception as exc:
        return web.json_response({"running": False, "error": str(exc)}, status=400)


async def api_health(request):
    return web.json_response(
        {
            "status": "ok",
            "service": "livetalking",
            "sessions": len(session_manager.list_sessions()),
        },
        headers={"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"},
    )


async def api_v1_voices(request):
    voices_map = _load_avatar_voices_map()
    presets = [
        "vi-VN-HoaiMyNeural",
        "vi-VN-NamMinhNeural",
        "en-US-JennyNeural",
        "zh-CN-XiaoxiaoNeural",
    ]
    uploaded_voices = []
    voices = []
    seen = set()
    for aid, info in (voices_map or {}).items():
        if not isinstance(info, dict):
            info = {}
        uploaded_voices.append({
            "name": aid,
            "ref_audio": info.get("ref_audio") or info.get("vi", ""),
            "model": info.get("model", ""),
        })
        if aid not in seen:
            voices.append(aid)
            seen.add(aid)
    for preset in presets:
        if preset not in seen:
            voices.append(preset)
            seen.add(preset)
    return web.json_response(
        {"voices": voices, "uploaded_voices": uploaded_voices},
        headers={"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"},
    )


def _register_extra_routes(app: web.Application):
    app.router.add_get("/health", api_health)
    app.router.add_get("/v1/voices", api_v1_voices)
    app.router.add_get("/v1/audio/voices", api_v1_voices)
    app.router.add_get("/api/sessions", api_sessions_list)
    app.router.add_get("/sessions", api_sessions_list)
    app.router.add_get("/admin/sessions", api_sessions_list)
    app.router.add_get("/api/tasks", api_tasks_list)
    app.router.add_get("/api/virtualcam/status", api_virtualcam_status)
    app.router.add_get("/api/rtmp/status", api_rtmp_status)
    app.router.add_get("/api/avatar_voices", api_avatar_voices)
    app.router.add_post("/api/asr/transcribe", api_asr_transcribe)

    extra_pages = {
        "/asr": "web/asr/index.html",
        "/asr/index.html": "web/asr/index.html",
        "/avatar.html": "web/avatar.html",
        "/avatars.html": "web/avatars.html",
        "/admin.html": "web/admin.html",
        "/dashboard.html": "web/dashboard.html",
        "/admin-en.html": "web/admin-en.html",
        "/avatars-en.html": "web/avatars-en.html",
        "/avatar-en.html": "web/avatar-en.html",
        "/tts/index-en.html": "web/tts/index-en.html",
        "/webrtcapi.html": "web/webrtcapi.html",
        "/webrtcapi-asr.html": "web/webrtcapi-asr.html",
        "/rtmpapi.html": "web/rtmpapi.html",
        "/rtmpchat.html": "web/rtmpchat.html",
        "/rtcpushapi.html": "web/rtcpushapi.html",
        "/rtcpushchat.html": "web/rtcpushchat.html",
        "/index-whep.html": "web/index-whep.html",
        "/client.js": "web/client.js",
        "/whep.js": "web/whep.js",
        "/srs.sdk.js": "web/srs.sdk.js",
        "/live-toggle.js": "web/live-toggle.js",
        "/lip-sync-guard.js": "web/lip-sync-guard.js",
    }
    for route_path, file_path in extra_pages.items():
        if _Path(file_path).is_file():
            if file_path.endswith(".html"):
                app.router.add_get(
                    route_path,
                    lambda req, fp=file_path: web.FileResponse(fp, headers=NO_STORE_HEADERS),
                )
            else:
                app.router.add_get(route_path, lambda req, fp=file_path: web.FileResponse(fp))
    if _Path("web/asr").is_dir():
        app.router.add_static("/asr/", path="web/asr", name="asr_static")
# === [END AUTO-ENABLED FEATURES] ===
