import os
import shutil
from aiohttp import web
from server.admin_db import upsert_avatar, list_avatars as db_list_avatars, init_db
from utils.logger import get_logger

logger = get_logger("AvatarRoutes")
AVATARS_DIR = "data/avatars"


async def handle_list_avatars(request: web.Request) -> web.Response:
    """Trả về danh sách nhân vật từ DB kết hợp kiểm tra thư mục thực tế."""
    os.makedirs(AVATARS_DIR, exist_ok=True)
    init_db()
    rows = {r["avatar_id"]: r for r in db_list_avatars()}

    result = []
    for name in sorted(os.listdir(AVATARS_DIR)):
        folder = os.path.join(AVATARS_DIR, name)
        if not os.path.isdir(folder):
            continue
        has_video = os.path.exists(os.path.join(folder, "source.mp4"))
        meta = rows.get(name, {})
        result.append({
            "avatar_id": name,
            "name": meta.get("name", name),
            "model": meta.get("model", "wav2lip"),
            "img_size": meta.get("img_size", 256),
            "description": meta.get("description", ""),
            "has_video": has_video,
            "frames": 1 if has_video else 0,
        })
    return web.json_response({"avatars": result})


async def handle_upload_avatar(request: web.Request) -> web.Response:
    """Nhận form multipart từ Modal Tạo nhân vật mới và lưu source.mp4."""
    reader = await request.multipart()
    avatar_id = ""
    name = ""
    model = "wav2lip"
    img_size = 256
    description = ""
    saved_path = None

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "avatar_id":
            avatar_id = (await part.text()).strip()
        elif part.name == "name":
            name = (await part.text()).strip()
        elif part.name == "model":
            model = (await part.text()).strip() or "wav2lip"
        elif part.name == "img_size":
            try:
                img_size = int((await part.text()).strip())
            except ValueError:
                img_size = 256
        elif part.name == "description":
            description = (await part.text()).strip()
        elif part.name == "file" and avatar_id:
            target_dir = os.path.join(AVATARS_DIR, avatar_id)
            os.makedirs(target_dir, exist_ok=True)
            saved_path = os.path.join(target_dir, "source.mp4")
            with open(saved_path, "wb") as f:
                while True:
                    chunk = await part.read_chunk(65536)
                    if not chunk:
                        break
                    f.write(chunk)

    if not avatar_id or not saved_path:
        return web.json_response({"error": "Thiếu avatar_id hoặc tệp video."}, status=400)

    upsert_avatar(
        avatar_id=avatar_id,
        name=name or avatar_id,
        model=model,
        img_size=img_size,
        description=description,
    )
    logger.info(f"Đã tạo nhân vật '{avatar_id}' (model={model}, img_size={img_size})")
    return web.json_response({
        "message": f"Đã tạo nhân vật {avatar_id} thành công!",
        "avatar_id": avatar_id,
    })


async def handle_delete_avatar(request: web.Request) -> web.Response:
    """Xóa thư mục nhân vật theo avatar_id."""
    avatar_id = request.match_info.get("avatar_id", "").strip()
    if not avatar_id:
        return web.json_response({"error": "Thiếu avatar_id."}, status=400)
    target_dir = os.path.join(AVATARS_DIR, avatar_id)
    if os.path.isdir(target_dir):
        shutil.rmtree(target_dir)
        logger.info(f"Đã xóa nhân vật '{avatar_id}'")
        return web.json_response({"message": f"Đã xóa {avatar_id}."})
    return web.json_response({"error": "Không tìm thấy nhân vật."}, status=404)


def setup_avatar_routes(app: web.Application):
    app.router.add_get("/api/avatars", handle_list_avatars)
    app.router.add_post("/api/avatars/upload", handle_upload_avatar)
    app.router.add_delete("/api/avatars/{avatar_id}", handle_delete_avatar)
