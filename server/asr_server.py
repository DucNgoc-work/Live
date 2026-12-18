from aiohttp import web

async def asr_health(request):
    return web.json_response({"status": "ok", "mode": "browser-speech-api"})

def setup_asr_routes(app: web.Application):
    app.router.add_get("/api/asr/health", asr_health)
