"""
Muxed A/V Chunk Renderer & Persistent Cache for LiveTalking.

Mỗi câu văn bản được:
1. Tổng hợp thành âm thanh PCM 48kHz mono (ưu tiên giọng thật ref_voice.wav / cache).
2. Render đủ số khung hình khẩu hình tương ứng đúng độ dài file âm thanh ở 25fps.
3. Ghép cứng (mux) hình + tiếng bằng FFmpeg thành 1 tệp .mp4 (H.264 + AAC) đồng bộ tuyệt đối.
4. Lưu cache bền vững tại data/muxed_cache/<hash>.mp4 để phát lặp 24/7 với 0% độ trễ.
"""
import asyncio
import hashlib
import inspect
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import wave
from pathlib import Path
from typing import Awaitable, Callable

import cv2
import numpy as np

from config import get_audio_lip_offset_frames, get_gesture_speed, get_model_offset_ms
from utils.logger import get_logger

logger = get_logger("MuxedRenderer")

MUXED_CACHE_DIR = os.path.join("data", "muxed_cache")
MUXED_FPS = 25
MUXED_MAX_DIM = int(os.getenv("MUXED_MAX_DIM", "960"))

_GLOBAL_RENDER_LOCK = threading.Lock()
_AVATAR_LOCKS: dict[str, threading.Lock] = {}
_AVATAR_LOCKS_GUARD = threading.Lock()
_INFLIGHT_FUTURES: dict[str, asyncio.Future] = {}
_CHUNK_ERRORS: dict[str, str] = {}
_BG_QUEUE_LOCK = asyncio.Lock()


def _sanitize_chunk_id(chunk_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", str(chunk_id or ""))
    return clean[:40] or hashlib.sha1(str(time.time_ns()).encode("utf-8")).hexdigest()[:24]


def get_chunk_status(chunk_id: str) -> dict:
    """Trả về trạng thái hiện tại của chunk .mp4 (non-blocking, < 1ms)."""
    if not chunk_id:
        return {"chunk_id": "", "ready": False, "state": "error", "error": "chunk_id rỗng"}
    if get_cached_mp4(chunk_id):
        return {"chunk_id": chunk_id, "ready": True, "state": "ready", "error": ""}
    err = _CHUNK_ERRORS.get(chunk_id)
    if err:
        return {"chunk_id": chunk_id, "ready": False, "state": "error", "error": err}
    fut = _INFLIGHT_FUTURES.get(chunk_id)
    if fut is not None and not fut.done():
        return {"chunk_id": chunk_id, "ready": False, "state": "rendering", "error": ""}
    return {"chunk_id": chunk_id, "ready": False, "state": "pending", "error": ""}


def _get_avatar_lock(avatar_id: str) -> threading.Lock:
    key = (avatar_id or "default").strip().lower()
    with _AVATAR_LOCKS_GUARD:
        lock = _AVATAR_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _AVATAR_LOCKS[key] = lock
        return lock


def make_chunk_id(
    avatar_id: str,
    model_name: str,
    text: str,
    voice_key: str,
    fps: int = MUXED_FPS,
    tail_idle_crossfade: bool = False,
    weight_name: str = "",
) -> str:
    """Tạo mã hash ổn định cho 1 đoạn video .mp4 đã mux theo avatar + model + weight_name + giọng + fps + gesture_speed + offset + câu nói (CFR 25fps v9)."""
    offset_f = get_audio_lip_offset_frames()
    gs = float(get_gesture_speed())
    tail_tag = "t1" if tail_idle_crossfade else "t0"
    w_tag = (weight_name or model_name or "").strip().lower()
    raw = (
        f"{(avatar_id or '').strip().lower()}|{(model_name or '').strip().lower()}|w={w_tag}|"
        f"{(text or '').strip()}|{(voice_key or '').strip()}|"
        f"fps{int(fps)}|gs{gs:.2f}|off{offset_f}|{tail_tag}|cfr25v12"
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _chunk_mp4_path(chunk_id: str) -> str:
    cache_dir = Path(MUXED_CACHE_DIR).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir / f"{_sanitize_chunk_id(chunk_id)}.mp4")


def get_cached_mp4(chunk_id: str) -> str | None:
    if not chunk_id:
        return None
    p = _chunk_mp4_path(chunk_id)
    if os.path.isfile(p) and os.path.getsize(p) > 4096:
        return p
    return None


def _write_pcm48k_wav(pcm_48k: np.ndarray, wav_path: str) -> None:
    arr = np.asarray(pcm_48k, dtype=np.int16).reshape(-1)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(arr.tobytes())


def _resize_frame_keep_hd(frame: np.ndarray, max_dim: int = MUXED_MAX_DIM) -> tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    longest = max(h, w)
    if max_dim > 0 and longest > max_dim:
        scale = float(max_dim) / float(longest)
        new_w = max(2, int(round(w * scale)) & ~1)
        new_h = max(2, int(round(h * scale)) & ~1)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA), new_w, new_h
    new_w = max(2, w & ~1)
    new_h = max(2, h & ~1)
    if new_w != w or new_h != h:
        frame = frame[:new_h, :new_w]
    return frame, new_w, new_h


def render_muxed_mp4_sync(
    avatar,
    pcm_48k: np.ndarray,
    out_mp4: str,
    fps: int = MUXED_FPS,
    batch_size: int = 4,
    tail_idle_crossfade: bool = False,
) -> str:
    """
    Render đồng bộ tuyệt đối toàn bộ khung hình khẩu hình khớp từng mẫu âm thanh PCM 48kHz,
    sau đó pipe thẳng vào FFmpeg để đóng gói thành H.264 + AAC MP4 (+faststart).
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Không tìm thấy FFmpeg trên PATH để ghép cứng video + âm thanh (.mp4).")

    pcm = np.asarray(pcm_48k, dtype=np.int16).reshape(-1)
    if pcm.size == 0:
        raise ValueError("Dữ liệu âm thanh PCM rỗng, không thể render đoạn .mp4.")

    out_path = Path(out_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_chunk_id(out_path.stem)
    out_mp4 = str(out_path.parent / f"{stem}.mp4")
    fps = MUXED_FPS
    duration_sec = pcm.size / 48000.0
    n_frames = max(1, int(round(duration_sec * fps)))

    # Chuẩn hóa nhẹ độ lớn âm thanh CHỈ cho bộ trích xuất đặc trưng khẩu hình (giữ nguyên âm gốc cho AAC)
    pcm_for_lip = pcm
    peak_val = float(np.max(np.abs(pcm.astype(np.float32)))) if pcm.size else 0.0
    overall_rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2))) if pcm.size else 0.0
    if 64.0 < peak_val < (0.25 * 32767.0):
        gain = min(6.0, (0.65 * 32767.0) / peak_val)
        pcm_for_lip = np.clip(pcm.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)

    # Đệm 200ms (9600 mẫu @ 48kHz) mỗi đầu để cửa sổ 400ms (19200 mẫu) luôn đối xứng quanh t_target
    pad = 9600
    padded = np.pad(pcm_for_lip, (pad, pad), mode="constant")
    model_name = getattr(avatar, "model_name", "wav2lip")
    offset_ms = float(get_model_offset_ms(model_name) or 0.0)
    offset_frames = get_audio_lip_offset_frames()
    total_offset_ms = offset_ms + (offset_frames * (1000.0 / float(fps)))
    offset_samples = int(round(total_offset_ms * 48.0))

    windows: list[np.ndarray] = []
    for i in range(n_frames):
        center = pad + int(round((i + 0.5) * 48000.0 / float(fps))) + offset_samples
        s = center - 9600
        e = s + 19200
        if s < 0:
            left_pad = np.zeros(-s, dtype=np.int16)
            seg = np.concatenate([left_pad, padded[0:max(0, e)]])
        elif e > padded.size:
            right_pad = np.zeros(e - padded.size, dtype=np.int16)
            seg = np.concatenate([padded[min(padded.size, s):padded.size], right_pad])
        else:
            seg = padded[s:e]
        if seg.size != 19200:
            seg = np.pad(seg[:19200], (0, max(0, 19200 - seg.size)), mode="constant")
        windows.append(seg)

    tmp_wav = str(out_path.parent / f"{stem}_tmp.wav")
    tmp_mp4 = str(out_path.parent / f"{stem}_tmp.mp4")
    tail_frames = 6 if tail_idle_crossfade else 0
    tail_silence_samples = int(round((tail_frames / float(fps)) * 48000.0)) if tail_frames > 0 else 0
    pcm_for_wav = np.concatenate([pcm, np.zeros(tail_silence_samples, dtype=np.int16)]) if tail_silence_samples > 0 else pcm
    if pcm_for_wav.size <= 0:
        raise ValueError("Dữ liệu pcm_for_wav rỗng sau khi chuẩn bị tail silence.")
    duration_total_sec = pcm_for_wav.size / 48000.0
    n_frames_total = n_frames + tail_frames
    _write_pcm48k_wav(pcm_for_wav, tmp_wav)
    if not os.path.isfile(tmp_wav) or os.path.getsize(tmp_wav) <= 44:
        raise RuntimeError(f"File WAV tạm không hợp lệ: {tmp_wav}")
    with wave.open(tmp_wav, "rb") as _wf_chk:
        if _wf_chk.getframerate() <= 0 or _wf_chk.getnchannels() <= 0 or _wf_chk.getnframes() <= 0:
            raise RuntimeError(f"Header WAV tạm lỗi: {tmp_wav}")

    avatar_id = getattr(avatar, "avatar_id", "default")
    lock = _get_avatar_lock(avatar_id)
    proc = None
    t0 = time.perf_counter()
    logger.info(
        f"[LipSync] Rendering {n_frames} frames for audio {duration_sec:.2f}s "
        f"(avatar={avatar_id}, model={model_name}, fps={fps}, offset_frames={offset_frames:+d}, total_offset_ms={total_offset_ms:+.1f})"
    )

    def _predict_base_indices(av, count: int) -> list[int]:
        frames_list = getattr(av, "frames", None) or []
        n_src = len(frames_list)
        if n_src <= 1:
            return [0] * count
        idx = int(getattr(av, "index", 0))
        direction = int(getattr(av, "direction", 1))
        step = max(0, int(getattr(av, "motion_stride", 1)))
        out_idxs: list[int] = []
        for _ in range(count):
            out_idxs.append(max(0, min(n_src - 1, idx)))
            if step > 0:
                idx += direction * step
                if idx >= n_src - 1:
                    idx = n_src - 1
                    direction = -1
                elif idx <= 0:
                    idx = 0
                    direction = 1
        return out_idxs

    active_lip_frames = 0
    max_mouth_diff = 0.0

    def _measure_diff(av, base_idx: int, rendered_img: np.ndarray):
        nonlocal active_lip_frames, max_mouth_diff
        frames_list = getattr(av, "frames", None) or []
        if not frames_list or base_idx >= len(frames_list):
            return
        orig = frames_list[base_idx]
        if orig.shape != rendered_img.shape:
            return
        diff = float(np.max(np.abs(rendered_img.astype(np.int16) - orig.astype(np.int16))))
        if diff > max_mouth_diff:
            max_mouth_diff = diff
        if diff > 5.0:
            active_lip_frames += 1

    try:
        with _GLOBAL_RENDER_LOCK, lock:
            # Bật cờ _in_muxed_sentence để không nhảy sang next_idle_frame() ở khoảng thở ngắn giữa câu
            avatar._in_muxed_sentence = True
            # Reset bộ lọc EMA khi bắt đầu dựng 1 câu mới để không lẫn trạng thái từ câu cũ
            if hasattr(avatar, "_ema_box"):
                avatar._ema_box = None
            if hasattr(avatar, "_prev_pred"):
                avatar._prev_pred = None
            if hasattr(avatar, "_speech_alpha"):
                avatar._speech_alpha = 0.0
            if hasattr(avatar, "_last_fade_pred"):
                avatar._last_fade_pred = None

            bs = max(1, int(batch_size or 2))
            has_whole_clip = (
                callable(getattr(avatar, "render_muxed_frames", None))
                and getattr(avatar, "model", None) is not None
            )
            has_batch = callable(getattr(avatar, "render_batch", None))

            all_base_idxs = _predict_base_indices(avatar, n_frames)
            rendered_all: list[np.ndarray] | None = None
            mel_frames_count = 0
            if has_whole_clip:
                sig_params = inspect.signature(avatar.render_muxed_frames).parameters
                if "offset_frames" in sig_params:
                    logger.info(f"[SYNC] Start {model_name} render: n_frames={n_frames} fps={fps} offset_frames={offset_frames:+d}")
                    res_clip = avatar.render_muxed_frames(
                        pcm_for_lip,
                        n_frames=n_frames,
                        fps=fps,
                        offset_frames=offset_frames,
                        batch_size=max(2, bs),
                    )
                else:
                    if getattr(avatar, "audio_feat", None) is None:
                        has_whole_clip = False
                        res_clip = None
                    else:
                        logger.info(f"[SYNC] Start {model_name} render: n_frames={n_frames} fps={fps} offset_samples={offset_samples:+d}")
                        res_clip = avatar.render_muxed_frames(
                            pcm_for_lip,
                            n_frames=n_frames,
                            fps=fps,
                            offset_samples=offset_samples,
                            batch_size=bs,
                        )
                if has_whole_clip:
                    if isinstance(res_clip, tuple):
                        rendered_all, mel_frames_count = res_clip
                    else:
                        rendered_all = res_clip
                    if not rendered_all:
                        raise RuntimeError(f"{model_name} render_muxed_frames không trả về khung hình nào.")
                    rendered_first = rendered_all
                    for b_idx, r_img in zip(all_base_idxs, rendered_all):
                        _measure_diff(avatar, b_idx, r_img)
            if rendered_all is None:
                # Render lô đầu tiên để lấy kích thước chuẩn (chẵn) cho FFmpeg
                first_batch = windows[:bs]
                first_base_idxs = all_base_idxs[: len(first_batch)]
                if has_batch and len(first_batch) > 1:
                    rendered_first = avatar.render_batch(first_batch)
                else:
                    rendered_first = [avatar.get_frame(w, force_lip=False) for w in first_batch]
                if not rendered_first:
                    raise RuntimeError("Model avatar không trả về khung hình nào.")
                for b_idx, r_img in zip(first_base_idxs, rendered_first):
                    _measure_diff(avatar, b_idx, r_img)

            first_scaled, out_w, out_h = _resize_frame_keep_hd(rendered_first[0], MUXED_MAX_DIM)

            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{out_w}x{out_h}",
                "-r", str(fps),
                "-i", "pipe:0",
                "-i", tmp_wav,
                "-r", str(fps),
                "-vf", f"fps={fps}",
                "-fps_mode", "cfr",
                "-af", "aresample=async=1:first_pts=0",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "16",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "128k",
                "-ar", "24000",
                "-ac", "1",
                "-movflags", "+faststart",
                "-shortest",
                tmp_mp4,
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            # Ghi nhớ khung hình cuối để cross-fade mượt về idle khi là câu cuối lượt
            last_rendered_frame = rendered_first[-1]

            try:
                assert proc.stdin is not None
                proc.stdin.write(first_scaled.tobytes())
                for f_img in rendered_first[1:]:
                    scaled, _, _ = _resize_frame_keep_hd(f_img, MUXED_MAX_DIM)
                    if scaled.shape[1] != out_w or scaled.shape[0] != out_h:
                        scaled = cv2.resize(scaled, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    proc.stdin.write(scaled.tobytes())

                if rendered_all is None:
                    for start_i in range(bs, n_frames, bs):
                        batch = windows[start_i : start_i + bs]
                        batch_base_idxs = all_base_idxs[start_i : start_i + len(batch)]
                        if has_batch and len(batch) > 1:
                            frames = avatar.render_batch(batch)
                        else:
                            frames = [avatar.get_frame(w, force_lip=False) for w in batch]
                        if frames:
                            last_rendered_frame = frames[-1]
                        for b_idx, f_img in zip(batch_base_idxs, frames):
                            _measure_diff(avatar, b_idx, f_img)
                            scaled, _, _ = _resize_frame_keep_hd(f_img, MUXED_MAX_DIM)
                            if scaled.shape[1] != out_w or scaled.shape[0] != out_h:
                                scaled = cv2.resize(scaled, (out_w, out_h), interpolation=cv2.INTER_AREA)
                            proc.stdin.write(scaled.tobytes())

                if tail_frames > 0 and last_rendered_frame is not None:
                    if not getattr(avatar, "_idle_closed_indices", None) and hasattr(avatar, "_select_natural_closed_idle_frames"):
                        avatar._select_natural_closed_idle_frames(count=45)
                    idle_indices = getattr(avatar, "_idle_closed_indices", None) or [0]
                    idle_target = avatar.frames[idle_indices[0]]
                    src_tail = last_rendered_frame
                    if idle_target.shape[:2] != src_tail.shape[:2]:
                        idle_target = cv2.resize(idle_target, (src_tail.shape[1], src_tail.shape[0]), interpolation=cv2.INTER_CUBIC)
                    for k in range(tail_frames):
                        w = float(k + 1) / float(tail_frames)
                        blended = cv2.addWeighted(src_tail, 1.0 - w, idle_target, w, 0)
                        scaled, _, _ = _resize_frame_keep_hd(blended, MUXED_MAX_DIM)
                        if scaled.shape[1] != out_w or scaled.shape[0] != out_h:
                            scaled = cv2.resize(scaled, (out_w, out_h), interpolation=cv2.INTER_AREA)
                        proc.stdin.write(scaled.tobytes())
                    avatar._idle_idx = 0
                    avatar._idle_dir = 1
                try:
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            except (BrokenPipeError, OSError):
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass

        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait(timeout=180)
        if ret != 0 or not os.path.isfile(tmp_mp4) or os.path.getsize(tmp_mp4) <= 4096:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg mux thất bại (rc={ret}): {err_msg}")

        os.replace(tmp_mp4, out_mp4)
        elapsed = time.perf_counter() - t0
        mp4_dur = -1.0
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin:
            try:
                pr = subprocess.run(
                    [ffprobe_bin, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", out_mp4],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                )
                if pr.returncode == 0 and pr.stdout.strip():
                    mp4_dur = float(pr.stdout.strip())
            except Exception:
                pass
        delta_ms = (mp4_dur - duration_total_sec) * 1000.0 if mp4_dur > 0 else 0.0
        if active_lip_frames == 0 and overall_rms > 0.005:
            logger.warning(
                f"[LipSync WARNING] Không phát hiện thay đổi khẩu hình so với khung gốc! "
                f"(avatar={avatar_id}, model={model_name}, rms={overall_rms:.4f})"
            )
        try:
            from server.model_weights import get_avatar_weight_tag
            weight_file = get_avatar_weight_tag(avatar)
        except Exception:
            weight_file = os.path.basename(str(getattr(avatar, "checkpoint_path", "") or model_name))
        logger.info(
            f"[SYNC] Mux done {os.path.basename(out_mp4)} ({out_w}x{out_h}@{fps}fps CFR) | "
            f"model_used={model_name}, weight_file={weight_file}, mel_frames={mel_frames_count}, video_frames={n_frames_total} (tail={tail_frames}), "
            f"audio_lip_offset={offset_frames:+d}, duration_wav={duration_total_sec:.3f}s, duration_mp4={mp4_dur:.3f}s, "
            f"delta_s={delta_ms / 1000.0:+.4f}s, active_lip={active_lip_frames}/{n_frames}, max_mouth_diff={max_mouth_diff:.1f}, render_time_s={elapsed:.2f}s"
        )
        return out_mp4
    except Exception:
        try:
            traceback.print_exc()
        except Exception:
            pass
        logger.error(f"[MuxedRenderer] Lỗi render_muxed_mp4_sync:\n{traceback.format_exc()}")
        raise
    finally:
        avatar._in_muxed_sentence = False
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        for tmp in (tmp_wav, tmp_mp4):
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


async def render_or_get_chunk(
    chunk_id: str,
    avatar,
    text: str,
    synth_coro_factory: Callable[[], Awaitable[tuple[np.ndarray, str]]],
    fps: int = MUXED_FPS,
) -> tuple[str, str, float, bool]:
    """
    Trả về (mp4_path, used_engine, duration_sec, cached).
    - Nếu đã có sẵn .mp4 trong data/muxed_cache/ -> trả ngay <2ms (0% CPU).
    - Chống dựng trùng nếu nhiều request gọi cùng chunk_id.
    """
    cached = get_cached_mp4(chunk_id)
    if cached:
        return cached, "mp4_cache", 0.0, True

    loop = asyncio.get_running_loop()
    inflight = _INFLIGHT_FUTURES.get(chunk_id)
    if inflight is not None and not inflight.done():
        await inflight
        cached2 = get_cached_mp4(chunk_id)
        if cached2:
            return cached2, "mp4_cache", 0.0, True

    fut = loop.create_future()
    _INFLIGHT_FUTURES[chunk_id] = fut
    out_mp4 = _chunk_mp4_path(chunk_id)
    try:
        pcm_48k, used_engine = await synth_coro_factory()
        await asyncio.to_thread(render_muxed_mp4_sync, avatar, pcm_48k, out_mp4, fps, 4)
        dur = round(float(len(pcm_48k)) / 48000.0, 2)
        if not fut.done():
            fut.set_result(out_mp4)
        return out_mp4, used_engine, dur, False
    except Exception as exc:
        if not fut.done():
            fut.set_exception(exc)
        raise
    finally:
        if _INFLIGHT_FUTURES.get(chunk_id) is fut:
            _INFLIGHT_FUTURES.pop(chunk_id, None)


def schedule_background_chunks(tasks_spec: list[dict]) -> None:
    """
    Đăng ký Future ngay lập tức cho các câu 1..K-1 trước khi trả HTTP response,
    sau đó dựng tuần tự trên nền trong lúc trình duyệt đang phát câu 0.
    """
    if not tasks_spec:
        return
    loop = asyncio.get_running_loop()
    pending_items: list[tuple[dict, asyncio.Future]] = []

    for spec in tasks_spec:
        cid = spec["chunk_id"]
        _CHUNK_ERRORS.pop(cid, None)
        if get_cached_mp4(cid):
            continue
        existing = _INFLIGHT_FUTURES.get(cid)
        if existing is not None and not existing.done():
            continue
        fut = loop.create_future()
        _INFLIGHT_FUTURES[cid] = fut
        pending_items.append((spec, fut))

    if not pending_items:
        return

    async def _worker():
        async with _BG_QUEUE_LOCK:
            for spec, fut in pending_items:
                cid = spec["chunk_id"]
                if fut.done():
                    continue
                try:
                    cached = get_cached_mp4(cid)
                    if cached:
                        fut.set_result(cached)
                        continue
                    out_mp4 = _chunk_mp4_path(cid)
                    logger.info(f"[SYNC] Start TTS clone chunk={cid[:8]} text='{spec.get('text', '')[:50]}'")
                    pcm_48k, _eng = await asyncio.wait_for(spec["synth_coro_factory"](), timeout=120.0)
                    pcm_f = np.asarray(pcm_48k, dtype=np.float32) / 32768.0
                    c_rms = float(np.sqrt(np.mean(pcm_f ** 2))) if pcm_f.size else 0.0
                    c_db = 20.0 * float(np.log10(max(c_rms, 1e-6)))
                    logger.info(
                        f"[SYNC] TTS ready chunk={cid[:8]} engine={_eng} duration_wav={pcm_f.size / 48000.0:.3f}s "
                        f"sample_rate=48000Hz rms_db={c_db:.1f}dB"
                    )
                    await asyncio.wait_for(
                        asyncio.to_thread(
                            render_muxed_mp4_sync,
                            spec["avatar"],
                            pcm_48k,
                            out_mp4,
                            spec.get("fps", MUXED_FPS),
                            4,
                            bool(spec.get("is_last_chunk", False)),
                        ),
                        timeout=120.0,
                    )
                    if not fut.done():
                        fut.set_result(out_mp4)
                except asyncio.TimeoutError:
                    err_msg = "TimeoutError: quá 120s cho TTS/render câu trên CPU."
                    logger.error(f"[SYNC] {err_msg} chunk={cid[:8]}")
                    while len(_CHUNK_ERRORS) >= 64:
                        _CHUNK_ERRORS.pop(next(iter(_CHUNK_ERRORS)), None)
                    _CHUNK_ERRORS[cid] = err_msg
                    if not fut.done():
                        fut.set_result("")
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    try:
                        traceback.print_exc()
                    except Exception:
                        pass
                    logger.warning(
                        f"[Muxed BG] Lỗi dựng câu '{spec.get('text', '')[:40]}': {err_msg}\n{traceback.format_exc()}"
                    )
                    while len(_CHUNK_ERRORS) >= 64:
                        _CHUNK_ERRORS.pop(next(iter(_CHUNK_ERRORS)), None)
                    _CHUNK_ERRORS[cid] = err_msg
                    if not fut.done():
                        fut.set_result("")
                finally:
                    if _INFLIGHT_FUTURES.get(cid) is fut:
                        _INFLIGHT_FUTURES.pop(cid, None)

    loop.create_task(_worker())


async def wait_for_chunk(chunk_id: str, timeout: float = 240.0) -> str | None:
    """Chờ đoạn .mp4 sẵn sàng (nếu đang dựng trên nền) rồi trả về đường dẫn tệp."""
    cached = get_cached_mp4(chunk_id)
    if cached:
        return cached
    fut = _INFLIGHT_FUTURES.get(chunk_id)
    if fut is not None and not fut.done():
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
        except Exception as exc:
            logger.warning(f"[Muxed] Chờ chunk {chunk_id} gặp lỗi/timeout: {exc}")
    return get_cached_mp4(chunk_id)


def clear_muxed_cache() -> int:
    """Xóa toàn bộ tệp cache .mp4 và file tạm trong data/muxed_cache/."""
    _CHUNK_ERRORS.clear()
    if not os.path.isdir(MUXED_CACHE_DIR):
        return 0
    removed = 0
    for fn in os.listdir(MUXED_CACHE_DIR):
        fp = os.path.join(MUXED_CACHE_DIR, fn)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
                removed += 1
            except OSError:
                pass
    return removed


def cleanup_muxed_cache(max_files: int = 200, max_age_sec: int = 7 * 86400) -> int:
    """Dọn các đoạn .mp4 cũ và file tạm rác để chạy ổn định 24/7."""
    if not os.path.isdir(MUXED_CACHE_DIR):
        return 0
    now = time.time()
    removed = 0
    mp4s: list[tuple[float, str]] = []
    for fn in os.listdir(MUXED_CACHE_DIR):
        fp = os.path.join(MUXED_CACHE_DIR, fn)
        if not os.path.isfile(fp):
            continue
        low = fn.lower()
        if low.endswith((".tmp.mp4", ".tmp.wav", ".tmp")):
            try:
                if (now - os.path.getmtime(fp)) > 600:
                    os.remove(fp)
                    removed += 1
            except OSError:
                pass
            continue
        if low.endswith(".mp4"):
            try:
                mp4s.append((os.path.getmtime(fp), fp))
            except OSError:
                continue
    mp4s.sort(key=lambda x: x[0], reverse=True)
    for idx, (mtime, fp) in enumerate(mp4s):
        if idx >= max_files or (now - mtime) > max_age_sec:
            try:
                os.remove(fp)
                removed += 1
            except OSError:
                pass
    return removed
