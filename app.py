from aiohttp import web
from config import CONFIG
from server.routes import setup_routes
from server.webrtc import cleanup_pcs
from utils.logger import get_logger

logger = get_logger("App")

async def on_shutdown(app):
    logger.info("Đang đóng các kết nối WebRTC...")
    await cleanup_pcs()

def create_app() -> web.Application:
    app = web.Application()
    setup_routes(app)
    app.on_shutdown.append(on_shutdown)
    return app

if __name__ == "__main__":
    host = CONFIG["server"]["host"]
    port = CONFIG["server"]["port"]
    logger.info(f"Khởi chạy {CONFIG['project']['name']} tại http://localhost:{port}")
    web.run_app(create_app(), host=host, port=port)
