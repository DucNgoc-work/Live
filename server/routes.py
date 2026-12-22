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

async def video_feed(request):
    avatar_id = (request.query.get("avatar_id") or "ngoclinh").strip()
    frames_dir = os.path.join("data", "avatars", avatar_id, "frames")
    img_paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not img_paths:
        frames_dir = os.path.join("data", "avatars", "phuongloan", "frames")
        img_paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not img_paths:
        return web.Response(status=404, text="Không tìm thấy khung hình avatar.")

    frames = []
    for path in img_paths:
        with open(path, "rb") as f:
            frames.append(f.read())

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
        },
    )
    await resp.prepare(request)

    idx, step = 0, 1
    try:
        while True:
            jpg = frames[idx]
            await resp.write(
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            if len(frames) > 1:
                idx += step
                if idx >= len(frames) - 1:
                    idx, step = len(frames) - 1, -1
                elif idx <= 0:
                    idx, step = 0, 1
            await asyncio.sleep(0.04)  # ~25fps
    except (asyncio.CancelledError, ConnectionResetError):
        pass
    return resp


async def api_tts_play(request):
    text = (request.query.get("text") or "").strip()
    voice = (request.query.get("voice") or "vi-VN-HoaiMyNeural").strip()
    if not text:
        return web.Response(status=400, text="Thiếu nội dung text")
    from auto_tts_lang import get_voice_for_text
    voice = get_voice_for_text(text, request.query.get('lang', 'auto'))
    communicate = edge_tts.Communicate(text, voice)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return web.Response(body=bytes(audio), content_type="audio/mpeg")

def setup_routes(app: web.Application):
    register_avatar_preview_routes(app)
    app.router.add_get("/", index)
    app.router.add_get("/video_feed", video_feed)
    app.router.add_get("/api/tts_play", api_tts_play)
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
    app.router.add_post("/api/rtmp/start", rtmp_start)
    app.router.add_post("/api/rtmp/stop", rtmp_stop)
    app.router.add_post("/api/virtualcam/start", virtualcam_start)
    app.router.add_post("/api/virtualcam/stop", virtualcam_stop)
    setup_avatar_routes(app)
    setup_asr_routes(app)
    app.router.add_static("/web/", path="web", name="web")
