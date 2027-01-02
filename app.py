import argparse
import asyncio
import os
import shutil
import sys

# Chuẩn hóa encoding UTF-8 an toàn trên Windows UCRT64 (tránh [Errno 22] Invalid argument)
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass



def _relaunch_in_cuda_venv() -> None:
    """
    `python app.py` bằng Python cài chung (PyTorch bản CPU) thì MuseTalk bị khóa dù máy có card NVIDIA.
    Có sẵn venv với PyTorch CUDA thì chạy lại chính lệnh này bằng venv. Đọc torch/version.py nên không phải nạp torch.
    """
    import importlib.util
    import re
    import subprocess
    from pathlib import Path

    def has_cuda_build(version_py: Path) -> bool:
        try:
            return bool(re.search(r"^cuda\b.*=\s*['\"]", version_py.read_text(encoding="utf-8", errors="replace"), re.M))
        except OSError:
            return False

    if os.getenv("ENABLE_GPU_MODELS", "").strip().lower() in ("0", "false", "no", "off") or os.getenv("LIVE_VENV_RELAUNCHED"):
        return
    if not shutil.which("nvidia-smi"):
        return
    spec = importlib.util.find_spec("torch")
    if spec and spec.origin and has_cuda_build(Path(spec.origin).with_name("version.py")):
        return
    venv = Path(__file__).resolve().parent / "venv"
    python = next((p for p in (venv / "Scripts" / "python.exe", venv / "bin" / "python") if p.is_file()), None)
    if python is None or not any(has_cuda_build(p) for pat in ("Lib/site-packages", "lib/python3*/site-packages") for p in venv.glob(f"{pat}/torch/version.py")):
        return
    print(f"[GPU] {sys.executable} chỉ có PyTorch bản CPU, chuyển sang {python}", flush=True)
    proc = subprocess.Popen([str(python), *sys.argv], env={**os.environ, "LIVE_VENV_RELAUNCHED": "1"})
    while True:
        try:
            sys.exit(proc.wait())
        except KeyboardInterrupt:
            continue  # Ctrl+C đã tới cả tiến trình con, chờ nó tắt gọn


if __name__ == "__main__":
    _relaunch_in_cuda_venv()

# Chỉ giới hạn luồng khi chạy CPU. Phải đặt trước khi nạp PyTorch nên dò card bằng nvidia-smi thay vì torch.cuda
if os.getenv("ENABLE_GPU_MODELS", "").strip().lower() in ("0", "false", "no", "off") or not shutil.which("nvidia-smi"):
    for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_name] = "2"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("COQUI_TOS_AGREED", "1")

import torch

from utils.device import configure_runtime, get_runtime_capabilities, h264_nvenc_error, release_vram

configure_runtime()

from aiohttp import web
from config import CONFIG, set_model_offset_ms
from server.routes import cleanup_temp_media_files, setup_routes
from server.session_manager import session_manager
from server.webrtc import cleanup_pcs, prewarm_default_avatar
from streamout.webrtc import configure_webrtc_bitrate
from utils.logger import get_logger
from utils.ref_voice import find_ref_wav

logger = get_logger("App")


async def _maintenance_loop():
    """Bảo trì định kỳ mỗi 10 phút: dọn file tạm (.wav/.mp3/.mp4) và RAM cache cho chế độ chạy 24/7."""
    while True:
        try:
            await asyncio.sleep(600)
            stats = await asyncio.to_thread(cleanup_temp_media_files)
            session_manager.prune_stale(max_idle_sec=1800.0)
            release_vram()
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
        find_ref_wav(avatar_id),
        str((CONFIG.get("tts", {}) or {}).get("ref_file") or "").strip(),
        "data/avatars/chinh/ref.wav",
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
    default_id = str(avatar_cfg.get("default_id") or avatar_cfg.get("name") or "minhthu").strip()
    default_model = str(avatar_cfg.get("model") or "wav2lip").strip().lower()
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


@web.middleware
async def _revalidate_pages(request, handler):
    """HTML/JS luôn phải hỏi lại server, nếu không trình duyệt giữ bản giao diện cũ sau khi cập nhật."""
    resp = await handler(request)
    path = request.path.lower()
    if path.endswith((".html", ".js")) or path in ("/", "/admin", "/dashboard", "/avatars", "/en"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def create_app() -> web.Application:
    # Cho phép tải lên trọng số .pth/.pt/.onnx dạng stream tối đa 2 GB
    app = web.Application(client_max_size=2 * 1024 * 1024 * 1024, middlewares=[_revalidate_pages])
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
    parser.add_argument("--REF_FILE", "--ref_file", dest="ref_file", type=str, default=None, help="File giọng mẫu .wav (VD: data/avatars/mai/ref.wav)")
    parser.add_argument("--REF_TEXT", "--ref_text", dest="ref_text", type=str, default=None, help="Nội dung văn bản của file giọng mẫu")
    parser.add_argument("--voice", type=str, default=None, help="Giọng mặc định (file .wav hoặc tên giọng EdgeTTS)")
    parser.add_argument("--sovits_url", type=str, default=None, help="URL máy chủ GPT-SoVITS nếu dùng --tts sovits")
    parser.add_argument("--llm", action="store_true", help="Bật chế độ Chat AI (LLM)")
    parser.add_argument("--offset_ms", type=float, default=None, help="Bù độ trễ khẩu hình tổng (ms)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size suy luận (0 hoặc bỏ trống = tự chọn theo VRAM)")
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
        CONFIG.setdefault("avatar", {})["batch_size"] = int(args.batch_size) if args.batch_size > 0 else "auto"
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
    caps = get_runtime_capabilities()
    device_info = f"CUDA {caps['gpu_name']} {caps['vram_gb']}GB" if caps["has_cuda"] else f"CPU ({torch.get_num_threads()} threads)"
    if caps["has_cuda"]:
        enc = "h264_nvenc" if caps["h264_nvenc"] else f"libx264 (NVENC không chạy được: {h264_nvenc_error()})"
        logger.info(f"[GPU] batch={caps['batch_sizes']} | mã hóa video: {enc}")
    elif shutil.which("nvidia-smi"):
        logger.warning(
            f"[GPU] Máy có card NVIDIA nhưng PyTorch {torch.__version__} của {sys.executable} không dùng được CUDA. "
            "Hãy chạy bằng venv/Scripts/python (Windows) hoặc venv/bin/python (Linux)."
        )
    logger.info(
        f"Khởi chạy {CONFIG['project']['name']} tại http://localhost:{port} (ALL-IN-ONE: WebRTC + TTS + viXTTS in-process) | "
        f"transport={CONFIG.get('server', {}).get('transport', 'webrtc')} | "
        f"device={device_info} | avatar={CONFIG['avatar'].get('default_id')} | "
        f"model={CONFIG['avatar'].get('model')} | batch={CONFIG['avatar'].get('batch_size')} | "
        f"fps={webrtc_cfg.get('video_fps', 25)} | bitrate={int(webrtc_cfg.get('video_bitrate_bps', 3000000))//1000}kbps"
    )
    web.run_app(create_app(), host=host, port=port)
