# Tự động nạp đủ 3 engine avatar vào AVATAR_REGISTRY
try:
    import avatars.musetalk_avatar
    import avatars.ultralight_avatar
except Exception as e:
    print("Cảnh báo nạp musetalk/ultralight:", e)

# Đăng ký chuẩn wav2lip vào AVATAR_REGISTRY
from registry import AVATAR_REGISTRY
try:
    from avatars.wav2lip_avatar import Wav2LipAvatar
    AVATAR_REGISTRY.register("wav2lip")(Wav2LipAvatar)
except Exception as e:
    print("Cảnh báo đăng ký wav2lip:", e)


# Đảm bảo đăng ký wav2lip vào registry
try:
    from registry import register_avatar
    from avatars.wav2lip_avatar import Wav2LipAvatar
    register_avatar("wav2lip")(Wav2LipAvatar)
except Exception:
    pass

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
