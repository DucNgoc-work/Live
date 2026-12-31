import os
import re
import shutil
import subprocess

from aiohttp import web

from server.admin_db import (
    upsert_avatar,
    list_avatars as db_list_avatars,
    init_db,
)
from server.task_manager import task_manager
from utils.async_utils import run_in_thread
from utils.audio import extract_ref_wav_from_video
from utils.logger import get_logger
from avatars.wav2lip.genavatar import generate_avatar as generate_wav2lip_avatar
from avatars.ultralight.genavatar import generate_avatar as generate_ultralight_avatar


logger = get_logger("AvatarRoutes")
AVATARS_DIR = "data/avatars"
BUILDABLE_MODELS = {"wav2lip", "ultralight"}
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

# Theo dõi avatar đang được xử lý để tránh chạy Build trùng.
_BUILDING_AVATARS = set()


def _count_images(folder: str) -> int:
    if not os.path.isdir(folder):
        return 0
    return sum(
        1
        for filename in os.listdir(folder)
        if filename.lower().endswith(IMAGE_EXTS)
        and os.path.isfile(os.path.join(folder, filename))
    )


def _extract_clean_ref_voice_wav(video_path: str, out_wav: str, max_seconds: float = 9.5) -> bool:
    """Trích xuất đoạn giọng mẫu sạch 24kHz mono PCM WAV bằng FFmpeg (fallback PyAV)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and os.path.isfile(video_path):
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", "0",
            "-t", f"{max_seconds:.1f}",
            "-i", video_path,
            "-vn",
            "-ac", "1",
            "-ar", "24000",
            "-af", "highpass=f=80,lowpass=f=11000,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "pcm_s16le",
            out_wav,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) >= 1024:
                return True
            logger.warning(f"FFmpeg tách giọng mẫu lỗi ({proc.returncode}): {proc.stderr.strip()}")
        except Exception as exc:
            logger.warning(f"FFmpeg tách giọng mẫu exception: {exc}")
    return extract_ref_wav_from_video(video_path, out_wav)


def _valid_avatar_id(avatar_id: str) -> bool:
    return bool(
        avatar_id
        and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", avatar_id)
    )


def _find_avatar_ref_wav(folder: str) -> str:
    for fname in ("ref_voice.wav", "ref.wav"):
        candidate = os.path.join(folder, fname)
        if os.path.isfile(candidate):
            return candidate
    return ""


async def handle_list_avatars(request: web.Request) -> web.Response:
    """Trả về danh sách avatar và số khung hình thực tế."""
    os.makedirs(AVATARS_DIR, exist_ok=True)
    init_db()

    rows = {r["avatar_id"]: r for r in db_list_avatars()}
    result = []

    for name in sorted(os.listdir(AVATARS_DIR)):
        folder = os.path.join(AVATARS_DIR, name)

        if not os.path.isdir(folder):
            continue

        has_video = os.path.isfile(
            os.path.join(folder, "source.mp4")
        )
        has_ref_audio = bool(_find_avatar_ref_wav(folder))

        frames_dir = os.path.join(folder, "frames")
        frame_count = _count_images(frames_dir)
        if frame_count == 0:
            frame_count = _count_images(os.path.join(folder, "full_imgs"))

        meta = rows.get(name, {})
        model_name = str(meta.get("model", "wav2lip") or "wav2lip").strip().lower()

        result.append({
            "avatar_id": name,
            "name": meta.get("name", name),
            "model": model_name,
            "img_size": meta.get("img_size", 168 if model_name == "ultralight" else 256),
            "description": meta.get("description", ""),
            "has_video": has_video,
            "has_ref_audio": has_ref_audio,
            "has_frames": frame_count > 0,
            "frames": frame_count,
            "building": name in _BUILDING_AVATARS,
            "can_build": has_video and model_name in BUILDABLE_MODELS,
        })

    return web.json_response({"avatars": result})


async def handle_upload_avatar(request: web.Request) -> web.Response:
    """Nhận video multipart và lưu thành source.mp4."""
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

            if not _valid_avatar_id(avatar_id):
                return web.json_response(
                    {"error": "Avatar ID không hợp lệ."},
                    status=400,
                )

            if avatar_id in _BUILDING_AVATARS:
                return web.json_response(
                    {"error": "Avatar đang được xử lý, chưa thể tải video mới."},
                    status=409,
                )

        elif part.name == "name":
            name = (await part.text()).strip()

        elif part.name == "model":
            model = ((await part.text()).strip() or "wav2lip").lower()

        elif part.name == "img_size":
            try:
                img_size = int((await part.text()).strip())
            except ValueError:
                img_size = 168 if model == "ultralight" else 256

        elif part.name == "description":
            description = (await part.text()).strip()

        elif part.name == "file":
            if not avatar_id:
                return web.json_response(
                    {"error": "Cần gửi avatar_id trước tệp video."},
                    status=400,
                )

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
        return web.json_response(
            {"error": "Thiếu avatar_id hoặc tệp video."},
            status=400,
        )

    upsert_avatar(
        avatar_id=avatar_id,
        name=name or avatar_id,
        model=model,
        img_size=img_size,
        description=description,
    )

    avatar_dir = os.path.join(AVATARS_DIR, avatar_id)
    ref_voice_path = os.path.join(avatar_dir, "ref_voice.wav")
    ref_wav_path = os.path.join(avatar_dir, "ref.wav")
    ref_text_path = os.path.join(avatar_dir, "ref_text.txt")

    extracted_ref = await run_in_thread(
        _extract_clean_ref_voice_wav,
        saved_path,
        ref_voice_path,
    )
    if extracted_ref and os.path.isfile(ref_voice_path):
        try:
            shutil.copyfile(ref_voice_path, ref_wav_path)
        except Exception as exc:
            logger.warning(f"Không copy được ref_voice.wav -> ref.wav: {exc}")
    else:
        extracted_ref = await run_in_thread(
            extract_ref_wav_from_video,
            saved_path,
            ref_wav_path,
        )

    if not os.path.isfile(ref_text_path):
        try:
            with open(ref_text_path, "w", encoding="utf-8") as f:
                f.write("")
        except Exception as exc:
            logger.warning(f"Không tạo được ref_text.txt cho '{avatar_id}': {exc}")

    logger.info(
        f"Đã tạo nhân vật '{avatar_id}' "
        f"(model={model}, img_size={img_size}, ref_voice={extracted_ref})"
    )

    return web.json_response({
        "message": f"Đã tải video cho nhân vật {avatar_id} thành công!",
        "avatar_id": avatar_id,
        "has_ref_audio": extracted_ref,
        "ref_voice_path": ref_voice_path.replace("\\", "/") if (extracted_ref and os.path.isfile(ref_voice_path)) else "",
    })


async def handle_build_avatar(request: web.Request) -> web.Response:
    """Tạo frames/*.jpg và coords.json từ source.mp4 ở luồng nền."""

    try:
        data = await request.json()
    except Exception:
        return web.json_response(
            {"error": "Dữ liệu JSON không hợp lệ."},
            status=400,
        )

    if not isinstance(data, dict):
        return web.json_response(
            {"error": "Dữ liệu gửi lên không hợp lệ."},
            status=400,
        )

    avatar_id = str(data.get("avatar_id") or "").strip()

    if not _valid_avatar_id(avatar_id):
        return web.json_response(
            {"error": "Avatar ID không hợp lệ."},
            status=400,
        )

    root_dir = os.path.realpath(AVATARS_DIR)
    target_dir = os.path.realpath(
        os.path.join(AVATARS_DIR, avatar_id)
    )

    if os.path.commonpath([root_dir, target_dir]) != root_dir:
        return web.json_response(
            {"error": "Đường dẫn avatar không hợp lệ."},
            status=400,
        )

    video_path = os.path.join(target_dir, "source.mp4")

    if not os.path.isfile(video_path):
        return web.json_response(
            {"error": "Không tìm thấy video source.mp4 của avatar."},
            status=404,
        )

    rows = {
        r["avatar_id"]: r
        for r in db_list_avatars()
    }

    meta = rows.get(avatar_id, {})
    model = str(data.get("model") or meta.get("model") or "wav2lip").strip().lower()
    img_size = int(meta.get("img_size") or (168 if model == "ultralight" else 256))

    if model not in BUILDABLE_MODELS:
        return web.json_response(
            {
                "error": (
                    f"Avatar đang sử dụng model '{model}'. "
                    "Chức năng Build hiện hỗ trợ Wav2Lip và Ultralight."
                )
            },
            status=400,
        )

    if avatar_id in _BUILDING_AVATARS:
        return web.json_response(
            {"error": "Avatar này đang được xử lý."},
            status=409,
        )

    async def _build_job():
        try:
            logger.info(
                f"Bắt đầu tạo dữ liệu avatar '{avatar_id}' (model={model})"
            )

            if model == "ultralight":
                result = await run_in_thread(
                    generate_ultralight_avatar,
                    video_path,
                    avatar_id,
                    img_size,
                )
            else:
                result = await run_in_thread(
                    generate_wav2lip_avatar,
                    video_path,
                    avatar_id,
                )

            ref_wav_path = os.path.join(target_dir, "ref.wav")
            if not os.path.isfile(ref_wav_path):
                await run_in_thread(
                    extract_ref_wav_from_video,
                    video_path,
                    ref_wav_path,
                )

            logger.info(
                f"Hoàn tất tạo avatar '{avatar_id}' ({model}): "
                f"{result['frames']} frames"
            )

        finally:
            _BUILDING_AVATARS.discard(avatar_id)

    _BUILDING_AVATARS.add(avatar_id)

    try:
        task_id = task_manager.create_task(
            f"build_avatar:{avatar_id}",
            _build_job(),
        )
    except Exception:
        _BUILDING_AVATARS.discard(avatar_id)
        logger.exception(
            f"Không thể khởi tạo Build cho avatar '{avatar_id}'"
        )

        return web.json_response(
            {"error": "Không thể khởi tạo tác vụ Build."},
            status=500,
        )

    return web.json_response(
        {
            "status": "accepted",
            "task_id": task_id,
            "avatar_id": avatar_id,
            "message": (
                f"Đã bắt đầu tạo dữ liệu cho avatar {avatar_id}."
            ),
        },
        status=202,
    )


async def handle_delete_avatar(request: web.Request) -> web.Response:
    """Xóa thư mục avatar."""
    avatar_id = request.match_info.get("avatar_id", "").strip()

    if not _valid_avatar_id(avatar_id):
        return web.json_response(
            {"error": "Avatar ID không hợp lệ."},
            status=400,
        )

    if avatar_id in _BUILDING_AVATARS:
        return web.json_response(
            {"error": "Avatar đang được xử lý, không thể xóa lúc này."},
            status=409,
        )

    target_dir = os.path.join(AVATARS_DIR, avatar_id)

    if os.path.isdir(target_dir):
        shutil.rmtree(target_dir)

        logger.info(f"Đã xóa nhân vật '{avatar_id}'")

        return web.json_response({
            "message": f"Đã xóa {avatar_id}."
        })

    return web.json_response(
        {"error": "Không tìm thấy nhân vật."},
        status=404,
    )


async def handle_avatar_ref_audio(request: web.Request) -> web.Response:
    """Trả về tệp giọng mẫu của nhân vật (ưu tiên ref_voice.wav, dự phòng ref.wav; tự tách từ source.mp4 nếu thiếu)."""
    avatar_id = request.match_info.get("avatar_id", "").strip()
    if not _valid_avatar_id(avatar_id):
        return web.json_response({"error": "Avatar ID không hợp lệ."}, status=400)

    target_dir = os.path.join(AVATARS_DIR, avatar_id)
    ref_wav_path = _find_avatar_ref_wav(target_dir)
    video_path = os.path.join(target_dir, "source.mp4")

    if not ref_wav_path and os.path.isfile(video_path):
        primary_wav = os.path.join(target_dir, "ref_voice.wav")
        legacy_wav = os.path.join(target_dir, "ref.wav")
        await run_in_thread(_extract_clean_ref_voice_wav, video_path, primary_wav)
        if os.path.isfile(primary_wav) and not os.path.isfile(legacy_wav):
            try:
                shutil.copy2(primary_wav, legacy_wav)
            except Exception:
                pass
        ref_wav_path = _find_avatar_ref_wav(target_dir)

    if not ref_wav_path:
        return web.json_response(
            {"error": f"Nhân vật '{avatar_id}' không có âm thanh gốc (ref_voice.wav / ref.wav)."},
            status=404,
        )

    return web.FileResponse(
        ref_wav_path,
        headers={"Cache-Control": "no-cache"},
    )


def setup_avatar_routes(app: web.Application):
    app.router.add_get(
        "/api/avatars",
        handle_list_avatars,
    )

    app.router.add_get(
        "/api/avatars/{avatar_id}/ref_audio",
        handle_avatar_ref_audio,
    )

    app.router.add_post(
        "/api/avatars/upload",
        handle_upload_avatar,
    )

    app.router.add_post(
        "/api/avatars/build",
        handle_build_avatar,
    )

    app.router.add_delete(
        "/api/avatars/{avatar_id}",
        handle_delete_avatar,
    )
