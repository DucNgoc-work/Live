import asyncio
import json
from pathlib import Path
import cv2
import numpy as np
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


def _shift_tone(img, box, limit: float, contrast: float = 0.0):
    """Đưa sáng và độ ấm của da mặt về gần mức chung (LAB 165/140/148), mỗi kênh lệch tối đa `limit`."""
    x, y, w, h = [int(v) for v in box]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    face = lab[max(0, y + h // 4) : y + h, max(0, x + w // 5) : x + w * 4 // 5].reshape(-1, 3)
    if len(face):
        d = (np.float32([165, 140, 148]) - np.median(face, axis=0)) * 0.5
        lab += np.clip(d, -limit, limit) * np.float32([1.0, 0.5, 0.7])
    if contrast:
        lab[:, :, 0] += contrast * (lab[:, :, 0] - 128.0) * (1.0 - np.abs(lab[:, :, 0] - 128.0) / 128.0)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def make_preview(frame, box):
    """Ảnh nghỉ: chỉ chỉnh tối đa 2/255 để lúc chuyển sang video không thấy nhảy màu."""
    return _shift_tone(frame, box, 2.0)


def make_thumb(frame, box, size: int = 256):
    """Ảnh vuông đầu và vai cho ô chọn nhân vật: mặt ở giữa, đủ tóc, cắt phía trên bàn tay/cốc."""
    x, y, w, h = [int(v) for v in box]
    fh, fw = frame.shape[:2]
    side = min(int(h * 1.65), fh, fw)
    x0 = max(0, min(fw - side, x + w // 2 - side // 2))
    y0 = max(0, min(fh - side, y - int(h * 0.33)))
    img = _shift_tone(frame, box, 12.0, contrast=0.08)[y0 : y0 + side, x0 : x0 + side]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(1.25 * img.astype(np.float32) - 0.25 * cv2.GaussianBlur(img, (0, 0), 1.0), 0, 255).astype(np.uint8)


def _face_box(avatar_dir: Path):
    """Khung mặt tại đúng khung hình làm preview.jpg."""
    from avatars.coords import load_coords

    boxes = load_coords(str(avatar_dir), "wav2lip")[0]
    idx = json.loads((avatar_dir / "idle_indices.json").read_text(encoding="utf-8"))[0]
    return boxes[min(int(idx), len(boxes) - 1)]


def _thumb_jpeg(avatar_dir: Path) -> bytes:
    """thumb.jpg, tự dựng từ preview.jpg khi chưa có; thiếu tọa độ mặt thì trả preview.jpg."""
    thumb = avatar_dir / "thumb.jpg"
    if thumb.is_file():
        return thumb.read_bytes()
    jpg = _extract_preview_jpeg(avatar_dir)
    try:
        img = make_thumb(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), _face_box(avatar_dir))
        cv2.imwrite(str(thumb), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return thumb.read_bytes()
    except Exception:
        return jpg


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


def _avatar_items() -> list[dict]:
    from server.model_weights import get_avatar_readiness
    from server.webrtc import _resolve_avatar_model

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
            thumb = next((p for p in (d / "thumb.jpg", d / "preview.jpg") if p.is_file()), None)
            version = int(thumb.stat().st_mtime) if thumb else 0
            items.append({
                "id": d.name,
                "name": meta.get("name") or d.name,
                "model": _resolve_avatar_model(d.name, None),
                "models": get_avatar_readiness(d.name),
                "has_ref_voice": bool(find_ref_wav(d.name)),
                "thumb": f"/api/avatar_thumb/{d.name}?v={version}",
                "has_media": (d / "frames").is_dir() or (d / "full_imgs").is_dir() or (d / "source.mp4").is_file(),
            })
    return items


async def api_avatar_previews(request: web.Request) -> web.Response:
    return web.json_response({"avatars": await asyncio.to_thread(_avatar_items)})


async def api_avatar_thumb_image(request: web.Request) -> web.Response:
    avatar_dir = _safe_avatar_dir(request.match_info.get("avatar_id", "").strip())
    jpg = _thumb_jpeg(avatar_dir) if avatar_dir.is_dir() else b""
    if not jpg:
        raise web.HTTPNotFound(text="Nhân vật chưa có ảnh/video")
    return web.Response(body=jpg, content_type="image/jpeg", headers={"Cache-Control": "no-cache"})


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
    if "/api/avatar_thumb/{avatar_id}" not in existing:
        app.router.add_get("/api/avatar_thumb/{avatar_id}", api_avatar_thumb_image)
    if "/avatar-picker.js" not in existing:
        app.router.add_get("/avatar-picker.js", api_avatar_picker_js)
