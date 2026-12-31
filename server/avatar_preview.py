import json
from pathlib import Path
import cv2
from aiohttp import web
from config import CONFIG
from server.admin_db import list_avatars as db_list_avatars

AVATARS_ROOT = Path("data/avatars")
PICKER_JS = Path("web/avatar-picker.js")
VOICES_JSON = Path("data/avatar_voices.json")


def _load_voice_models() -> dict[str, str]:
    if not VOICES_JSON.is_file():
        return {}
    try:
        raw = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): str(v.get("model")).strip().lower()
            for k, v in raw.items()
            if isinstance(v, dict) and v.get("model")
        }
    except Exception:
        return {}


def _safe_avatar_dir(avatar_id: str) -> Path:
    clean = Path(avatar_id).name
    target = (AVATARS_ROOT / clean).resolve()
    if not str(target).startswith(str(AVATARS_ROOT.resolve())):
        raise web.HTTPBadRequest(text="Avatar ID không hợp lệ")
    return target


def _extract_preview_jpeg(avatar_dir: Path) -> bytes:
    for sub in ("frames", "full_imgs"):
        frames_dir = avatar_dir / sub
        if frames_dir.is_dir():
            for pattern in ("*.png", "*.jpg", "*.jpeg"):
                files = sorted(frames_dir.glob(pattern))
                if files:
                    img = cv2.imread(str(files[0]))
                    if img is not None:
                        mjpeg_q = max(60, min(100, int((CONFIG.get("webrtc") or {}).get("mjpeg_quality", 95) or 95)))
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), mjpeg_q])
                        if ok:
                            return buf.tobytes()

    video_path = avatar_dir / "source.mp4"
    if video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            mjpeg_q = max(60, min(100, int((CONFIG.get("webrtc") or {}).get("mjpeg_quality", 95) or 95)))
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), mjpeg_q])
            if ok_enc:
                return buf.tobytes()
    return b""


def _model_notes(avatar_dir: Path) -> dict:
    """Cảnh báo theo từng model khi nhân vật chưa có dữ liệu cần thiết."""
    notes = {}
    name = avatar_dir.name
    ul_root = Path("models/ultralight")
    checkpoints = (
        avatar_dir / "ultralight.pth", ul_root / f"{name}.pth", ul_root / name / "ultralight.pth", Path("models/ultralight.pth"),
    )
    if not any(p.is_file() for p in checkpoints):
        notes["ultralight"] = f"{name} chưa được huấn luyện cho Ultralight nên miệng chỉ chuyển động đơn giản. Hãy chọn Wav2Lip hoặc MuseTalk."
    if not (avatar_dir / "latents.pt").is_file():
        notes["musetalk"] = f"Lần đầu dùng MuseTalk với {name} cần thêm thời gian chuẩn bị dữ liệu."
    return notes


async def api_avatar_previews(request: web.Request) -> web.Response:
    items = []
    meta_map = {}
    voice_models = _load_voice_models()
    try:
        meta_map = {r["avatar_id"]: r for r in db_list_avatars()}
    except Exception:
        meta_map = {}
    if AVATARS_ROOT.is_dir():
        for d in sorted(AVATARS_ROOT.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            meta = meta_map.get(d.name, {})
            default_model = str((CONFIG.get("avatar", {}) or {}).get("model") or "wav2lip").strip().lower()
            model_name = str(meta.get("model") or voice_models.get(d.name) or default_model).strip().lower()
            items.append({
                "id": d.name,
                "name": meta.get("name") or d.name,
                "model": model_name,
                "thumb": f"/api/avatar_preview/{d.name}",
                "has_media": (d / "frames").is_dir() or (d / "full_imgs").is_dir() or (d / "source.mp4").is_file(),
                "model_notes": _model_notes(d),
            })
    return web.json_response({"avatars": items})


async def api_avatar_preview_image(request: web.Request) -> web.Response:
    avatar_id = request.match_info.get("avatar_id", "").strip()
    avatar_dir = _safe_avatar_dir(avatar_id)
    if not avatar_dir.is_dir():
        raise web.HTTPNotFound(text="Không tìm thấy nhân vật")
    jpg = _extract_preview_jpeg(avatar_dir)
    if not jpg:
        raise web.HTTPNotFound(text="Nhân vật chưa có ảnh/video")
    return web.Response(
        body=jpg,
        content_type="image/jpeg",
        headers={"Cache-Control": "no-cache"},
    )


async def api_avatar_picker_js(request: web.Request) -> web.Response:
    if not PICKER_JS.is_file():
        raise web.HTTPNotFound(text="Thiếu web/avatar-picker.js")
    return web.Response(
        text=PICKER_JS.read_text(encoding="utf-8"),
        content_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


def register_avatar_preview_routes(app: web.Application) -> None:
    existing = {r.canonical for r in app.router.resources()}
    if "/api/avatar_previews" not in existing:
        app.router.add_get("/api/avatar_previews", api_avatar_previews)
    if "/api/avatar_preview/{avatar_id}" not in existing:
        app.router.add_get("/api/avatar_preview/{avatar_id}", api_avatar_preview_image)
    if "/avatar-picker.js" not in existing:
        app.router.add_get("/avatar-picker.js", api_avatar_picker_js)
