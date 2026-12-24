
_PENDING_AUDIO = {}

from server.avatar_preview import register_avatar_preview_routes
import uuid
from aiohttp import web
from config import CONFIG
from registry import TTS_REGISTRY
import tts.edge  # noqa: F401
from llm import LLMClient
from server.webrtc import handle_offer
from server.session_manager import session_manager
from server.admin_db import admin_db
from server.asr_server import setup_asr_routes
from server.avatar_routes import setup_avatar_routes
from streamout.rtmp import rtmp_streamer
from streamout.virtualcam import virtualcam_streamer
from utils.logger import get_logger

logger = get_logger("Routes")

tts_engine_name = CONFIG.get("tts", {}).get("engine", "edge")
tts_voice = CONFIG.get("tts", {}).get("voice", "vi-VN-HoaiMyNeural")
try:
    tts_cls = TTS_REGISTRY.get(tts_engine_name)
except KeyError:
    tts_cls = TTS_REGISTRY.get("edge")
if tts_cls.__name__ == "EdgeTTS" and (not tts_voice or tts_voice.endswith(".wav") or "/" in tts_voice or "\\" in tts_voice):
    tts_voice = "vi-VN-HoaiMyNeural"
tts_engine = tts_cls(voice=tts_voice)
llm_client = LLMClient()


async def index(request):
    return web.FileResponse("web/index.html")


async def avatars_page(request):
    return web.FileResponse("web/avatars.html")


async def admin_page(request):
    return web.FileResponse("web/admin.html")


async def dashboard_page(request):
    return web.FileResponse("web/dashboard.html")


async def tts_page(request):
    return web.FileResponse("web/tts/index.html")


async def virtualcam_page(request):
    return web.FileResponse("web/virtualcam.html")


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

    reply = await llm_client.chat(text) if mode == "chat" else text
    pcm = await tts_engine.synthesize_pcm(reply)
    audio_track = session.get("audio_track")
    if audio_track is not None and hasattr(audio_track, "put_pcm") and len(pcm):
        audio_track.clear()
        audio_track.put_pcm(pcm)

    hist = session.setdefault("history", [])
    if mode == "chat":
        hist.append({"role": "user", "content": text})
        hist.append({"role": "assistant", "content": reply})
    if hasattr(admin_db, "add_log"):
        try:
            admin_db.add_log(session_id, mode, text, reply)
        except Exception:
            pass
    return web.json_response({"status": "ok", "sessionid": session_id, "reply": reply})


async def interrupt_talk(request):
    params = await request.json()
    session = session_manager.get(params.get("sessionid"))
    if session and session.get("audio_track") and hasattr(session["audio_track"], "clear"):
        session["audio_track"].clear()
    return web.json_response({"status": "interrupted"})


async def humanaudio(request):
    reader = await request.multipart()
    session_id = ""
    size = 0
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "sessionid":
            session_id = (await part.text()).strip()
        elif part.name in ("file", "audio"):
            data = await part.read(decode=False)
            size = len(data)
    session = session_manager.get(session_id)
    if not session:
        return web.json_response({"error": "Chưa kết nối WebRTC"}, status=400)
    return web.json_response({"status": "ok", "sessionid": session_id, "bytes": size})


async def record_video(request):
    params = await request.json() if request.can_read_body else {}
    return web.json_response({"status": "ok", "action": params.get("action", "toggle")})


async def set_audiotype(request):
    params = await request.json() if request.can_read_body else {}
    sid = params.get("sessionid")
    audiotype = params.get("audiotype", 1)
    session_manager.register(sid=sid or "default", model=f"audiotype:{audiotype}") if sid else None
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
    model = (request.query.get("model") or "wav2lip").strip().lower()
    session = session_manager.get(sid) if sid else None
    vtrack = session.get("video_track") if session else None

    if vtrack is None:
        from streamout.webrtc import AvatarVideoTrack
        from server.webrtc import _resolve_avatar_video
        vtrack = AvatarVideoTrack(_resolve_avatar_video(avatar_id), audio_track=None, avatar_id=avatar_id, model=model)

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
        },
    )
    await resp.prepare(request)
    try:
        while True:
            frame = await _asyncio.to_thread(vtrack.next_synced_frame, True)
            ok, buf = _cv2.imencode(".jpg", frame, [int(_cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            await _asyncio.sleep(0.04)
    except (_asyncio.CancelledError, ConnectionResetError):
        pass
    return resp


async def api_tts_play(request):
    text = ""
    voice = ""
    lang = "auto"
    if request.method == "POST":
        try:
            body = await request.json()
            text = (body.get("text") or "").strip()
            voice = (body.get("voice") or "").strip()
            lang = (body.get("lang") or "auto").strip()
        except Exception:
            pass
    if not text:
        text = (request.query.get("text") or "").strip()
    if not voice:
        voice = (request.query.get("voice") or "").strip()
    if lang == "auto":
        lang = (request.query.get("lang") or "auto").strip()

    if not text:
        return web.json_response({"error": "Thiếu nội dung text"}, status=400)

    from auto_tts_lang import get_voice_for_text, split_text_by_lang, VOICE_MAP
    explicit_edge_voice = voice if (voice and "Neural" in voice) else ""
    segments = split_text_by_lang(text) or [(lang if lang in VOICE_MAP else "vi", text)]

    async def _synth_segments(force_voice: str = "") -> bytes:
        buf = bytearray()
        for seg_lang, seg_txt in segments:
            if not seg_txt.strip():
                continue
            use_voice = force_voice or (
                explicit_edge_voice
                if (explicit_edge_voice and len(segments) == 1)
                else get_voice_for_text(seg_txt, lang if lang != "auto" else seg_lang)
            )
            comm = edge_tts.Communicate(seg_txt, use_voice)
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk.get("data", b""))
        return bytes(buf)

    try:
        audio_bytes = await _synth_segments()
        if not audio_bytes:
            audio_bytes = await _synth_segments(force_voice="vi-VN-HoaiMyNeural")
        if not audio_bytes:
            return web.json_response(
                {"error": "EdgeTTS trả về dữ liệu âm thanh rỗng (0 byte)."}, status=502
            )
        return web.Response(
            body=audio_bytes,
            content_type="audio/mpeg",
            headers={"Cache-Control": "no-store"},
        )
    except Exception as exc:
        logger.warning(f"Lỗi /api/tts_play ({voice}): {exc}")
        return web.json_response(
            {"error": f"Lỗi tổng hợp giọng nói EdgeTTS: {exc}"}, status=502
        )


def setup_routes(app: web.Application):
    register_avatar_preview_routes(app)
    app.router.add_get("/", index)
    app.router.add_get("/video_feed", video_feed)
    app.router.add_get("/api/tts_play", api_tts_play)
    app.router.add_post("/api/tts_play", api_tts_play)
    app.router.add_get('/index-en.html', lambda req: web.FileResponse('web/index-en.html'))
    app.router.add_get('/en', lambda req: web.FileResponse('web/index-en.html'))
    app.router.add_get("/dashboard", dashboard_page)
    app.router.add_get("/avatars", avatars_page)
    app.router.add_get("/admin", admin_page)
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


def _register_extra_routes(app: web.Application):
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
    }
    for route_path, file_path in extra_pages.items():
        if _Path(file_path).is_file():
            app.router.add_get(route_path, lambda req, fp=file_path: web.FileResponse(fp))
    if _Path("web/asr").is_dir():
        app.router.add_static("/asr/", path="web/asr", name="asr_static")
# === [END AUTO-ENABLED FEATURES] ===
