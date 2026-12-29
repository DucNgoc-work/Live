import argparse
import asyncio
import os
import sys

# Chuẩn hóa encoding UTF-8 an toàn trên Windows UCRT64 (tránh [Errno 22] Invalid argument)
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Khóa an toàn luồng CPU trước khi nạp PyTorch/OpenCV (tránh tranh chấp/Segmentation fault trên CPU)
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("COQUI_TOS_AGREED", "1")

import cv2
import torch

if not torch.cuda.is_available():
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
else:
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass

# Nạp engine avatar CPU (chỉ nạp musetalk khi có GPU CUDA để tránh chặn khởi động CPU)
try:
    import avatars.ultralight_avatar
    if torch.cuda.is_available():
        import avatars.musetalk_avatar
except Exception as e:
    print("Cảnh báo nạp ultralight/musetalk:", e)

# Đăng ký chuẩn wav2lip vào AVATAR_REGISTRY
from registry import AVATAR_REGISTRY
try:
    from avatars.wav2lip_avatar import Wav2LipAvatar
    AVATAR_REGISTRY.register("wav2lip")(Wav2LipAvatar)
except Exception as e:
    print("Cảnh báo đăng ký wav2lip:", e)

try:
    from registry import register_avatar
    from avatars.wav2lip_avatar import Wav2LipAvatar
    register_avatar("wav2lip")(Wav2LipAvatar)
except Exception:
    pass

from aiohttp import web
from config import CONFIG, set_model_offset_ms
from server.routes import cleanup_temp_media_files, setup_routes
from server.webrtc import cleanup_pcs, prewarm_default_avatar
from streamout.webrtc import configure_webrtc_bitrate
from utils.logger import get_logger

logger = get_logger("App")


async def _maintenance_loop():
    """Bảo trì định kỳ mỗi 10 phút: dọn file tạm (.wav/.mp3/.mp4) và RAM cache cho chế độ chạy 24/7."""
    import gc

    while True:
        try:
            await asyncio.sleep(600)
            stats = await asyncio.to_thread(cleanup_temp_media_files)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            logger.info(
                f"[24/7 Maintenance] cache_xoa={stats['removed_cache_files']}, "
                f"rec_xoa={stats['removed_recordings']}, "
                f"tts_cache={stats['tts_cache_items']}, pending={stats['pending_audio_items']}"
            )
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning(f"[24/7 Maintenance] Lỗi tạm thời: {exc}")


def _resolve_default_ref_wav(avatar_id: str) -> str:
    root = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        f"data/avatars/{avatar_id}/ref_voice.wav",
        f"data/avatars/{avatar_id}/ref.wav",
        str((CONFIG.get("tts", {}) or {}).get("ref_file") or "").strip(),
        "data/avatars/chinh/ref_voice.wav",
    ]
    for rel in candidates:
        if not rel:
            continue
        full = rel if os.path.isabs(rel) else os.path.join(root, rel)
        if os.path.isfile(full):
            return full
    return ""


async def _prewarm_local_vixtts(default_id: str):
    """Nạp trước model viXTTS trực tiếp in-process trên cổng 8030."""
    try:
        from tts.local_vixtts import ensure_loaded

        ref_wav = _resolve_default_ref_wav(default_id)
        await asyncio.to_thread(ensure_loaded, "models/vixtts", ref_wav)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"[LocalViXTTS] Prewarm lỗi (sẽ tự thử lại khi có yêu cầu /human): {exc}")


async def on_startup(app):
    # Làm nóng avatar mặc định và viXTTS nội bộ (in-process) ngay trên cổng 8030
    avatar_cfg = CONFIG.get("avatar", {}) or {}
    tts_cfg = CONFIG.get("tts", {}) or {}
    default_id = str(avatar_cfg.get("default_id") or avatar_cfg.get("name") or "phuongloan").strip()
    default_model = str(avatar_cfg.get("model") or "ultralight").strip().lower()
    app["prewarm_task"] = asyncio.create_task(prewarm_default_avatar(default_id, default_model))
    app["maintenance_task"] = asyncio.create_task(_maintenance_loop())

    engine = str(tts_cfg.get("engine") or "xtts").strip().lower()
    if engine in ("xtts", "vixtts", ""):
        app["vixtts_prewarm_task"] = asyncio.create_task(_prewarm_local_vixtts(default_id))


async def on_shutdown(app):
    for key in ("prewarm_task", "maintenance_task", "vixtts_prewarm_task"):
        task = app.get(key)
        if task and not task.done():
            task.cancel()
    logger.info("Đang đóng các kết nối WebRTC...")
    await cleanup_pcs()


def create_app() -> web.Application:
    # Cho phép tải lên trọng số .pth/.pt/.onnx dạng stream tối đa 2 GB
    app = web.Application(client_max_size=2 * 1024 * 1024 * 1024)
    setup_routes(app)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    return app


def _apply_cli_args():
    parser = argparse.ArgumentParser(description="LiveTalking Digital Human Server (All-in-One Port 8030)")
    parser.add_argument("--host", type=str, default=None, help="Địa chỉ bind (mặc định từ config.yaml)")
    parser.add_argument("--port", "--listenport", dest="port", type=int, default=None, help="Cổng HTTP/WebRTC/TTS duy nhất (mặc định 8030)")
    parser.add_argument("--transport", type=str, default=None, help="Chế độ truyền tải video (webrtc | rtmp | virtualcam, mặc định webrtc)")
    parser.add_argument("--avatar_id", type=str, default=None, help="Avatar mặc định (VD: mai, chinh, phuongloan)")
    parser.add_argument("--model", type=str, default=None, help="Model mặc định: ultralight | wav2lip | musetalk")
    parser.add_argument("--tts", type=str, default=None, help="Engine TTS: xtts (in-process) | sovits | edgetts")
    parser.add_argument("--REF_FILE", "--ref_file", dest="ref_file", type=str, default=None, help="File giọng mẫu .wav (VD: data/avatars/mai/ref_voice.wav)")
    parser.add_argument("--REF_TEXT", "--ref_text", dest="ref_text", type=str, default=None, help="Nội dung văn bản của file giọng mẫu")
    parser.add_argument("--voice", type=str, default=None, help="Giọng mặc định (file .wav hoặc tên giọng EdgeTTS)")
    parser.add_argument("--sovits_url", type=str, default=None, help="URL máy chủ GPT-SoVITS nếu dùng --tts sovits")
    parser.add_argument("--llm", action="store_true", help="Bật chế độ Chat AI (LLM)")
    parser.add_argument("--offset_ms", type=float, default=None, help="Bù độ trễ khẩu hình tổng (ms)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size suy luận (CPU khuyến nghị 2)")
    parser.add_argument("--W", "--width", dest="width", type=int, default=None, help="Chiều rộng video WebRTC tối đa (VD: 512)")
    parser.add_argument("--H", "--height", dest="height", type=int, default=None, help="Chiều cao video WebRTC tối đa (VD: 512)")
    parser.add_argument("--fps", type=int, default=None, help="FPS mục tiêu của luồng video (mặc định 25)")
    parser.add_argument("--bitrate", type=int, default=None, help="Bitrate video WebRTC mục tiêu (bps, mặc định 3000000 = 3Mbps)")
    parser.add_argument("--cpu_max_dim", type=int, default=None, help="Độ phân giải cạnh dài tối đa khi chạy CPU (VD: 512 hoặc 768)")
    args, _ = parser.parse_known_args()

    if args.host:
        CONFIG.setdefault("server", {})["host"] = args.host
    if args.port:
        CONFIG.setdefault("server", {})["port"] = args.port
    if args.transport:
        CONFIG.setdefault("server", {})["transport"] = args.transport.strip().lower()
    if args.avatar_id:
        CONFIG.setdefault("avatar", {})["default_id"] = args.avatar_id
        CONFIG.setdefault("avatar", {})["name"] = args.avatar_id
    if args.model:
        CONFIG.setdefault("avatar", {})["model"] = args.model.strip().lower()
    if args.tts:
        CONFIG.setdefault("tts", {})["engine"] = args.tts.strip().lower()
    if args.ref_file:
        CONFIG.setdefault("tts", {})["voice"] = args.ref_file.strip()
        CONFIG.setdefault("tts", {})["ref_file"] = args.ref_file.strip()
    if args.ref_text is not None:
        CONFIG.setdefault("tts", {})["ref_text"] = args.ref_text.strip()
    if args.voice:
        CONFIG.setdefault("tts", {})["voice"] = args.voice.strip()
    if args.sovits_url:
        os.environ["SOVITS_URL"] = args.sovits_url.strip()
        CONFIG.setdefault("tts", {})["sovits_url"] = args.sovits_url.strip()
    if args.llm:
        CONFIG.setdefault("llm", {})["enabled"] = True
    if args.offset_ms is not None:
        set_model_offset_ms("global", args.offset_ms)
    if args.batch_size is not None:
        CONFIG.setdefault("avatar", {})["batch_size"] = max(1, int(args.batch_size))
    if args.width is not None:
        CONFIG.setdefault("webrtc", {})["width"] = max(256, int(args.width))
        os.environ["WEBRTC_WIDTH"] = str(max(256, int(args.width)))
    if args.height is not None:
        CONFIG.setdefault("webrtc", {})["height"] = max(256, int(args.height))
        os.environ["WEBRTC_HEIGHT"] = str(max(256, int(args.height)))
    if args.fps is not None:
        fps_val = max(10, min(60, int(args.fps)))
        CONFIG.setdefault("webrtc", {})["video_fps"] = fps_val
        CONFIG.setdefault("avatar", {})["fps"] = fps_val
    if args.bitrate is not None:
        CONFIG.setdefault("webrtc", {})["video_bitrate_bps"] = max(500_000, int(args.bitrate))
    if args.cpu_max_dim is not None:
        os.environ["CPU_MAX_DIM"] = str(max(320, int(args.cpu_max_dim)))


if __name__ == "__main__":
    _apply_cli_args()
    configure_webrtc_bitrate()
    host = CONFIG["server"]["host"]
    port = int(CONFIG["server"].get("port") or 8030)
    webrtc_cfg = CONFIG.get("webrtc", {}) or {}
    device_info = "CUDA" if torch.cuda.is_available() else f"CPU ({torch.get_num_threads()} threads)"
    logger.info(
        f"Khởi chạy {CONFIG['project']['name']} tại http://localhost:{port} (ALL-IN-ONE: WebRTC + TTS + viXTTS in-process) | "
        f"transport={CONFIG.get('server', {}).get('transport', 'webrtc')} | "
        f"device={device_info} | avatar={CONFIG['avatar'].get('default_id')} | "
        f"model={CONFIG['avatar'].get('model')} | batch={CONFIG['avatar'].get('batch_size')} | "
        f"fps={webrtc_cfg.get('video_fps', 25)} | bitrate={int(webrtc_cfg.get('video_bitrate_bps', 3000000))//1000}kbps"
    )
    web.run_app(create_app(), host=host, port=port)
