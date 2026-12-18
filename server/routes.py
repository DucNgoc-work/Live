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
    params = await request.json()
    answer = await handle_offer(params["sdp"], params["type"], params.get("avatar_id"))
    return web.json_response(answer)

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

def setup_routes(app: web.Application):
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
