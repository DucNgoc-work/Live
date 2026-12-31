from pathlib import Path
import cv2
from aiohttp import web
from server.admin_db import list_avatars as db_list_avatars
from utils.ref_voice import find_ref_wav

AVATARS_ROOT = Path("data/avatars")
PICKER_JS = Path("web/avatar-picker.js")


def _safe_avatar_dir(avatar_id: str) -> Path:
    clean = Path(avatar_id).name
    target = (AVATARS_ROOT / clean).resolve()
    if not str(target).startswith(str(AVATARS_ROOT.resolve())):
        raise web.HTTPBadRequest(text="Avatar ID không hợp lệ")
    return target


def _extract_preview_jpeg(avatar_dir: Path) -> bytes:
    preview_file = avatar_dir / "preview.jpg"
    if preview_file.is_file() and preview_file.stat().st_size > 2048:
        return preview_file.read_bytes()

    # Ưu tiên khung ngậm miệng tự nhiên trong idle_indices.json để ảnh nghỉ sắc nét & khép môi
    pick_idx = 0
    idle_json = avatar_dir / "idle_indices.json"
    if idle_json.is_file():
        try:
            import json as _json
            idxs = _json.loads(idle_json.read_text(encoding="utf-8"))
            if isinstance(idxs, list) and idxs:
                pick_idx = max(0, int(idxs[0]))
        except Exception:
            pick_idx = 0

    for sub in ("frames", "full_imgs"):
        frames_dir = avatar_dir / sub
        if frames_dir.is_dir():
            for pattern in ("*.png", "*.jpg", "*.jpeg"):
                files = sorted(frames_dir.glob(pattern))
                if files:
                    chosen = files[min(pick_idx, len(files) - 1)]
                    img = cv2.imread(str(chosen))
                    if img is not None:
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        if ok:
                            data = buf.tobytes()
                            try:
                                preview_file.write_bytes(data)
                            except OSError:
                                pass
                            return data

    video_path = avatar_dir / "source.mp4"
    if video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok_enc:
                return buf.tobytes()
    return b""


async def api_avatar_previews(request: web.Request) -> web.Response:
    items = []
    meta_map = {}
    try:
        meta_map = {r["avatar_id"]: r for r in db_list_avatars()}
    except Exception:
        meta_map = {}
    if AVATARS_ROOT.is_dir():
        for d in sorted(AVATARS_ROOT.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            meta = meta_map.get(d.name, {})
            raw_model = str(meta.get("model") or "").strip().lower()
            if not raw_model:
                if (d / "coords.pkl").is_file() and (d / "face_imgs").is_dir():
                    raw_model = "ultralight"
                else:
                    raw_model = "wav2lip"
            items.append({
                "id": d.name,
                "name": meta.get("name") or d.name,
                "model": raw_model,
                "has_ref_voice": bool(find_ref_wav(d.name)),
                "thumb": f"/api/avatar_preview/{d.name}",
                "has_media": (d / "frames").is_dir() or (d / "full_imgs").is_dir() or (d / "source.mp4").is_file(),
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
