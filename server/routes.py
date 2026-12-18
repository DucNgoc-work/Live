from aiohttp import web
from config import CONFIG
from tts import create_tts
from llm import LLMClient
from server.webrtc import handle_offer
from server.session_manager import session_manager
from server.admin_db import admin_db
from server.avatar_routes import setup_avatar_routes
from server.asr_server import setup_asr_routes
from utils.logger import get_logger

logger = get_logger("Routes")
tts_engine = create_tts(
    engine=CONFIG["tts"]["engine"],
    voice=CONFIG["tts"]["voice"],
)
llm_client = LLMClient()

async def index(request):
    return web.FileResponse("web/index.html")

async def dashboard_page(request):
    return web.FileResponse("web/dashboard.html")

async def avatars_page(request):
    return web.FileResponse("web/avatars.html")

async def admin_page(request):
    return web.FileResponse("web/admin.html")

async def offer(request):
    try:
        params = await request.json()
        answer = await handle_offer(params["sdp"], params["type"], params.get("avatar_id"))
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
    text = params.get("text", "").strip()
    mode = params.get("type", "echo")

    session = session_manager.get(session_id)
    if not session:
        return web.json_response({"error": "Chưa kết nối WebRTC"}, status=400)
    if not text:
        return web.json_response({"error": "Thiếu nội dung"}, status=400)

    if mode == "chat":
        reply = await llm_client.chat(text, history=session["history"])
        session["history"].append({"role": "user", "content": text})
        session["history"].append({"role": "assistant", "content": reply})
    else:
        reply = text

    logger.info(f"[{session_id}] ({mode}) -> {reply}")
    pcm = await tts_engine.synthesize_pcm(reply)
    session["audio_track"].put_pcm(pcm)
    admin_db.add_log(session_id, mode, text, reply)

    return web.json_response({"status": "ok", "reply": reply})

async def interrupt_talk(request):
    params = await request.json()
    session = session_manager.get(params.get("sessionid"))
    if session:
        session["audio_track"].clear()
    return web.json_response({"status": "interrupted"})

async def admin_stats(request):
    return web.json_response({
        "sessions": session_manager.list_sessions(),
        "logs": admin_db.recent_logs(20),
    })


async def humanaudio(request):
    try:
        reader = await request.multipart()
        filename = None
        async for part in reader:
            if part.name == "file":
                filename = part.filename or "audio.wav"
                import os
                os.makedirs("data/uploads", exist_ok=True)
                out_path = os.path.join("data/uploads", filename)
                with open(out_path, "wb") as f:
                    while True:
                        chunk = await part.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)
        if not filename:
            return web.json_response({"error": "Thiếu tệp âm thanh"}, status=400)
        return web.json_response({"status": "ok", "message": f"Đã nhận tệp âm thanh: {filename}"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)

async def record_video(request):
    try:
        params = await request.json()
        action = params.get("type", "start")
        if action == "start":
            return web.json_response({"status": "ok", "message": "Đã bật chế độ ghi hình phiên WebRTC."})
        elif action == "download":
            return web.json_response({"status": "ok", "message": "Chưa có video đã quay nào trong phiên này."})
        return web.json_response({"status": "ok", "message": f"Đã xử lý lệnh quay: {action}"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)

async def set_audiotype(request):
    try:
        params = await request.json()
        audiotype = params.get("audiotype", 1)
        return web.json_response({"status": "ok", "message": f"Đã chuyển trạng thái audiotype sang chỉ mục {audiotype}."})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def tts_page(request):
    return web.FileResponse("web/tts/index.html")

async def set_audiotype(request):
    try:
        params = await request.json()
        audiotype = params.get("audiotype", 1)
        return web.json_response({"status": "ok", "message": f"Đã chuyển trạng thái audiotype sang chỉ mục {audiotype}."})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def avatar_detail_page(request):
    return web.FileResponse("web/avatar.html")

async def webrtcapi_page(request):
    return web.FileResponse("web/webrtcapi.html")

async def rtmpapi_page(request):
    return web.FileResponse("web/rtmpapi.html")

async def client_js(request):
    return web.FileResponse("web/client.js")


async def index_en_page(request):
    return web.FileResponse("web/index-en.html")

async def index_whep_page(request):
    return web.FileResponse("web/index-whep.html")

async def whep_js(request):
    return web.FileResponse("web/whep.js")


async def api_get_config(request):
    from config import load_config
    return web.json_response(load_config())

def setup_routes(app: web.Application):
    app.router.add_get("/api/config", api_get_config)
    app.router.add_get("/whep.js", whep_js)
    app.router.add_get("/index-whep.html", index_whep_page)
    app.router.add_get("/index-en.html", index_en_page)
    app.router.add_get("/client.js", client_js)
    app.router.add_get("/rtmpapi.html", rtmpapi_page)
    app.router.add_get("/webrtcapi.html", webrtcapi_page)
    app.router.add_get("/avatar.html", avatar_detail_page)
    app.router.add_get("/tts/index.html", tts_page)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/record", record_video)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_get("/", index)
    app.router.add_get("/dashboard", dashboard_page)
    app.router.add_get("/avatars", avatars_page)
    app.router.add_get("/admin", admin_page)
    app.router.add_post("/offer", offer)
    app.router.add_post("/human", human)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_get("/api/admin/stats", admin_stats)
    setup_avatar_routes(app)
    setup_asr_routes(app)
    app.router.add_static("/web/", path="web", name="web")
