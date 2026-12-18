from aiohttp import web
from utils.logger import get_logger

logger = get_logger("ASRServer")


async def api_asr_status(request: web.Request) -> web.Response:
    """Kiểm tra trạng thái dịch vụ nhận diện giọng nói (ASR)."""
    return web.json_response({
        "status": "ready",
        "engine": "web_speech_api",
        "language": "vi-VN",
    })


async def api_asr_transcribe(request: web.Request) -> web.Response:
    """Điểm cuối nhận dữ liệu âm thanh hoặc văn bản từ giao diện ASR."""
    try:
        data = await request.json()
        text = (data.get("text") or "").strip()
    except Exception:
        text = ""
    logger.info(f"ASR nhận được văn bản: {text!r}")
    return web.json_response({"text": text, "status": "ok"})


def setup_asr_routes(app: web.Application):
    app.router.add_get("/api/asr/status", api_asr_status)
    app.router.add_post("/api/asr/transcribe", api_asr_transcribe)
