import os
from aiohttp import web
from avatars.wav2lip.genavatar import generate_avatar
from server.task_manager import task_manager
from utils.async_utils import run_in_thread

AVATARS_ROOT = os.path.join("data", "avatars")

async def list_avatars(request):
    os.makedirs(AVATARS_ROOT, exist_ok=True)
    items = []
    for name in sorted(os.listdir(AVATARS_ROOT)):
        path = os.path.join(AVATARS_ROOT, name)
        if os.path.isdir(path):
            has_video = os.path.exists(os.path.join(path, "source.mp4"))
            has_frames = os.path.isdir(os.path.join(path, "frames"))
            items.append({"avatar_id": name, "has_video": has_video, "has_frames": has_frames})
    return web.json_response({"avatars": items})

async def build_avatar(request):
    params = await request.json()
    avatar_id = params.get("avatar_id", "mai").strip()
    video_path = os.path.join(AVATARS_ROOT, avatar_id, "source.mp4")
    if not os.path.exists(video_path):
        return web.json_response({"error": f"Không tìm thấy {video_path}"}, status=404)
    task_id = task_manager.submit(
        f"genavatar:{avatar_id}",
        run_in_thread(generate_avatar, video_path, avatar_id),
    )
    return web.json_response({"status": "queued", "task_id": task_id})

async def list_tasks(request):
    return web.json_response({"tasks": task_manager.list_tasks()})

def setup_avatar_routes(app: web.Application):
    app.router.add_get("/api/avatars", list_avatars)
    app.router.add_post("/api/avatars/build", build_avatar)
    app.router.add_get("/api/tasks", list_tasks)
