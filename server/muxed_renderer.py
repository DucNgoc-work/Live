"""
Muxed A/V Chunk Renderer & Persistent Cache for LiveTalking.

Mỗi câu văn bản được:
1. Tổng hợp thành âm thanh PCM 24kHz mono (đúng tần số viXTTS trả về, không đổi lên 48kHz) (ưu tiên giọng thật ref.wav / cache).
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
from contextlib import contextmanager
from pathlib import Path
from typing import Awaitable, Callable

import cv2
import numpy as np

from avatars.coords import COORDS_FILES
from config import get_lip_offset_frames, get_gesture_speed, get_model_offset_ms
from avatars.face_enhancer import enhancer_cache_name
from utils.face_enhancer import cache_tag, status as enhancer_status
from utils.avatar_profiles import get_profile, profile_signature
from utils.device import ensure_ffmpeg_on_path, get_device, video_encoder_args
from utils.logger import get_logger

logger = get_logger("MuxedRenderer")

MUXED_CACHE_DIR = os.path.join("data", "muxed_cache")
MUXED_FPS = 25
MUXED_SAMPLE_RATE = 24000
RENDER_VERSION = "v29"  # Tăng khi đổi thuật toán dựng hình/giọng để không phát lại cache cũ
MUXED_MAX_DIM = int(os.getenv("MUXED_MAX_DIM", "1280"))

_GLOBAL_RENDER_LOCK = threading.Lock()
_AVATAR_LOCKS: dict[str, threading.Lock] = {}
_AVATAR_LOCKS_GUARD = threading.Lock()
_INFLIGHT_FUTURES: dict[str, asyncio.Future] = {}
_CHUNK_ERRORS: dict[str, str] = {}
_BG_QUEUE_LOCK = asyncio.Lock()
_WANTED: dict[str, Callable[[], bool]] = {}  # câu nào còn cần dựng (người dùng có thể đã ngắt lời hoặc gửi đoạn mới)
_ACTIVE_JOBS = 0  # số lượt văn bản đang dựng; luồng Live nền dựa vào đây để nhường CPU
_CHUNK_SECONDS: dict[str, list[float]] = {}  # theo model: thời gian thật tạo giọng + dựng hình của các câu gần nhất


def is_rendering() -> bool:
    return _ACTIVE_JOBS > 0


def average_chunk_seconds(model_name: str = "wav2lip") -> float:
    """Trung bình các câu vừa dựng xong của đúng model này; 0 nếu chưa dựng câu nào."""
    done = _CHUNK_SECONDS.get((model_name or "").lower())
    return round(sum(done) / len(done), 1) if done else 0.0


def _note_chunk_seconds(model_name: str, seconds: float) -> None:
    done = _CHUNK_SECONDS.setdefault((model_name or "").lower(), [])
    done.append(float(seconds))
    del done[:-8]


CHUNK_TIMEOUT_SEC = 120.0


@contextmanager
def try_render_lock():
    """Khóa suy luận chung, không chờ: dùng cho luồng trực tiếp để không chạy song song với dựng .mp4."""
    got = _GLOBAL_RENDER_LOCK.acquire(blocking=False)
    try:
        yield got
    finally:
        if got:
            _GLOBAL_RENDER_LOCK.release()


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
    is_first_chunk: bool = False,
    affine_align: bool = True,
    place: str = "",
) -> str:
    """Khóa cache của 1 câu: model, trọng số, avatar, giọng (kèm mtime), fps, lip_offset, văn bản và mọi thứ làm đổi hình."""
    voice = (voice_key or "").strip()
    try:
        st = os.stat(voice)
        voice = f"{Path(voice).resolve()}@{int(st.st_mtime)}:{st.st_size}"
    except OSError:
        pass
    coords_sig = ""
    for name in (COORDS_FILES.get((model_name or "").lower(), "coords.json"), "coords.json", "mouth_masks.npz", "face_geometry.npz", "ref_frames.json", "preview.jpg", "ultralight/quiet.npy"):
        try:
            coords_sig += f"{int(os.path.getmtime(os.path.join('data', 'avatars', avatar_id or '', name)))},"
        except OSError:
            coords_sig += "-,"
    raw = "|".join([
        f"model_name={(model_name or '').strip().lower()}",
        f"weight_file={(weight_name or model_name or '').strip().lower()}",
        f"gfpgan={enhancer_cache_name()}",
        cache_tag(),
        f"mask_preset={get_profile(avatar_id)['mask_preset']}",
        f"avatar_id={(avatar_id or '').strip().lower()}",
        f"voice={voice}",
        f"fps={int(fps)}",
        f"device={get_device()}",
        f"lip_offset={get_lip_offset_frames(model_name, avatar_id)}f{float(get_model_offset_ms(model_name) or 0.0):.0f}ms",
        f"speed={float(get_gesture_speed()):.2f}",
        f"data={coords_sig}",
        f"profile={profile_signature(avatar_id)}",
        f"affine={int(bool(affine_align))}",
        f"place={place}",
        f"first={int(bool(is_first_chunk))}",
        f"last={int(bool(tail_idle_crossfade))}",
        f"text={(text or '').strip()}",
        f"max_dim={MUXED_MAX_DIM}",
        f"encoder={' '.join(video_encoder_args())}",
        RENDER_VERSION,
    ])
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


def _write_pcm_wav(pcm: np.ndarray, wav_path: str, sample_rate: int) -> None:
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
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
    batch_size: int = 0,
    tail_idle_crossfade: bool = False,
    is_first_chunk: bool = False,
    timeout_sec: float = CHUNK_TIMEOUT_SEC,
    cancel_event: threading.Event | None = None,
    sample_rate: int = 48000,
    variant: int = 0,
    start_frame: int | None = None,
    quiet_edges: tuple[float, float] = (9.0, 9.0),
) -> str:
    """
    start_frame: vị trí khung đầu trong cả phiên. Có giá trị này thì khung nền chạy tiếp từ câu trước, không mờ về ảnh tĩnh
    ở hai đầu câu, và giữ lại tệp .wav cạnh .mp4 để ghép một đường tiếng liền mạch.
    Render đồng bộ tuyệt đối toàn bộ khung hình khẩu hình khớp từng mẫu âm thanh PCM,
    sau đó pipe thẳng vào FFmpeg để đóng gói thành H.264 + AAC MP4 (+faststart).
    """
    ffmpeg_bin = ensure_ffmpeg_on_path()
    if not ffmpeg_bin:
        raise RuntimeError("Không tìm thấy FFmpeg trên PATH hay trong venv để ghép cứng video + âm thanh (.mp4).")

    pcm = np.asarray(pcm_48k, dtype=np.int16).reshape(-1)
    if pcm.size == 0:
        raise ValueError("Dữ liệu âm thanh PCM rỗng, không thể render đoạn .mp4.")

    out_path = Path(out_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_chunk_id(out_path.stem)
    out_mp4 = str(out_path.parent / f"{stem}.mp4")
    fps = MUXED_FPS
    sr = int(sample_rate)
    duration_sec = pcm.size / float(sr)
    n_frames = max(1, int(round(duration_sec * fps)))

    # Chuẩn hóa nhẹ độ lớn âm thanh CHỈ cho bộ trích xuất đặc trưng khẩu hình (giữ nguyên âm gốc cho AAC)
    pcm_for_lip = pcm
    peak_val = float(np.max(np.abs(pcm.astype(np.float32)))) if pcm.size else 0.0
    overall_rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2))) if pcm.size else 0.0
    if 64.0 < peak_val < (0.25 * 32767.0):
        gain = min(6.0, (0.65 * 32767.0) / peak_val)
        pcm_for_lip = np.clip(pcm.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)

    model_name = getattr(avatar, "model_name", "wav2lip")
    offset_ms = float(get_model_offset_ms(model_name) or 0.0)
    offset_frames = get_lip_offset_frames(model_name, getattr(avatar, "avatar_id", ""))
    total_offset_ms = offset_ms + (offset_frames * (1000.0 / float(fps)))
    offset_samples = int(round(total_offset_ms * 48.0))

    def _build_windows() -> list[np.ndarray]:
        """Cửa sổ 400ms @ 48kHz quanh từng khung, chỉ cần cho model không dựng được cả câu một lượt."""
        from utils.audio import _resample_int16

        pad = 9600
        padded = np.pad(_resample_int16(pcm_for_lip, sr, 48000), (pad, pad), mode="constant")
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
        return windows

    tmp_wav = str(out_path.parent / f"{stem}_tmp.wav")
    tmp_mp4 = str(out_path.parent / f"{stem}_tmp.mp4")
    # Cả 3 model đều đưa miệng về khung preview.jpg trong khoảng lặng cuối câu, nên số khung luôn là round(trimmed_wav_s * fps)
    _write_pcm_wav(pcm, tmp_wav, sr)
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

    active_lip_frames = 0
    max_mouth_diff = 0.0

    def _measure_lip_motion(imgs: list[np.ndarray]) -> None:
        """Đếm khung mà vùng mặt thực sự đổi so với khung trước, để cảnh báo khi hình bị đứng."""
        nonlocal active_lip_frames, max_mouth_diff
        for prev, cur in zip(imgs[:-1], imgs[1:]):
            d = float(cv2.absdiff(prev[::4, ::4], cur[::4, ::4]).max())
            max_mouth_diff = max(max_mouth_diff, d)
            active_lip_frames += int(d > 5.0)

    def _should_stop() -> bool:
        return (time.perf_counter() - t_lock) > timeout_sec or (cancel_event is not None and cancel_event.is_set())

    t_lock = time.perf_counter()
    try:
        with _GLOBAL_RENDER_LOCK, lock:
            if hasattr(avatar, "sentence_timeout"):
                timeout_sec = max(timeout_sec, avatar.sentence_timeout(n_frames))
            t_lock = time.perf_counter()  # Giới hạn thời gian tính từ lúc tới lượt, không tính lúc chờ khóa
            if hasattr(avatar, "begin_sentence"):
                avatar.begin_sentence(n_frames, variant, start_frame, quiet_edges)
            # Bật cờ _in_muxed_sentence để không nhảy sang next_idle_frame() ở khoảng thở ngắn giữa câu
            avatar._in_muxed_sentence = True
            # Reset bộ lọc EMA khi bắt đầu dựng 1 câu mới để không lẫn trạng thái từ câu cũ
            if hasattr(avatar, "_ema_box"):
                avatar._ema_box = None
            if hasattr(avatar, "_prev_pred"):
                avatar._prev_pred = None

            bs = int(batch_size) if batch_size else int(getattr(avatar, "muxed_batch_size", 2))
            has_whole_clip = (
                callable(getattr(avatar, "render_muxed_frames", None))
                and getattr(avatar, "model", None) is not None
            )
            has_batch = callable(getattr(avatar, "render_batch", None))

            rendered_all: list[np.ndarray] | None = None
            mel_frames_count = 0
            if has_whole_clip:
                sig_params = inspect.signature(avatar.render_muxed_frames).parameters
                if "offset_frames" in sig_params:
                    logger.info(f"[SYNC] Start {model_name} render: n_frames={n_frames} fps={fps} offset_frames={offset_frames:+d}")
                    extra = {"should_stop": _should_stop} if "should_stop" in sig_params else {}
                    if "sample_rate" in sig_params:
                        extra["sample_rate"] = sr
                    res_clip = avatar.render_muxed_frames(
                        pcm_for_lip,
                        n_frames=n_frames,
                        fps=fps,
                        offset_frames=offset_frames + int(round(offset_ms * fps / 1000.0)),
                        batch_size=max(2, bs),
                        **extra,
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
                            **({"sample_rate": sr} if "sample_rate" in sig_params else {}),
                            **({"should_stop": _should_stop} if "should_stop" in sig_params else {}),
                        )
                if has_whole_clip:
                    if isinstance(res_clip, tuple):
                        rendered_all, mel_frames_count = res_clip
                    else:
                        rendered_all = res_clip
                    if not rendered_all:
                        raise RuntimeError(f"{model_name} render_muxed_frames không trả về khung hình nào.")
                    rendered_first = rendered_all
                    lip_diffs = getattr(avatar, "last_lip_diffs", None)
                    if lip_diffs:
                        max_mouth_diff = max(lip_diffs)
                        active_lip_frames = sum(d > 5.0 for d in lip_diffs)
                    else:
                        _measure_lip_motion(rendered_all)
            if rendered_all is None:
                # Render lô đầu tiên để lấy kích thước chuẩn (chẵn) cho FFmpeg
                windows = _build_windows()
                first_batch = windows[:bs]
                if has_batch and len(first_batch) > 1:
                    rendered_first = avatar.render_batch(first_batch)
                else:
                    rendered_first = [avatar.get_frame(w, force_lip=False) for w in first_batch]
                if not rendered_first:
                    raise RuntimeError("Model avatar không trả về khung hình nào.")
                _measure_lip_motion(rendered_first)

            t_wait = time.perf_counter()
            if getattr(avatar, "sentence_enhancer", None) is not None:
                avatar.sentence_enhancer.flush()  # luồng làm nét chạy gối với suy luận và ghép, chờ nốt phần còn lại
            enhance_wait_s = time.perf_counter() - t_wait

            first_scaled, out_w, out_h = _resize_frame_keep_hd(rendered_first[0], MUXED_MAX_DIM)

            # Đoạn của phiên liền mạch chỉ chứa hình, tiếng nằm ở .wav: có luồng AAC thì lúc ghép hình bị đẩy trễ 43 ms (phần mồi của AAC)
            audio_args = [] if start_frame is not None else [
                "-af", "aresample=async=1:first_pts=0", "-c:a", "aac", "-b:a", "128k",
                "-ar", str(sr if sr in (24000, 44100, 48000) else 24000), "-ac", "1", "-shortest",
            ]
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
                *(["-i", tmp_wav] if audio_args else []),
                "-r", str(fps),
                "-vf", f"fps={fps}",
                "-fps_mode", "cfr",
                *video_encoder_args(),
                *audio_args,
                "-movflags", "+faststart",
                tmp_mp4,
            ]
            t_mux = time.perf_counter()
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
                        if _should_stop():
                            raise TimeoutError(f"Quá {timeout_sec:.0f} giây khi dựng khẩu hình cho câu này.")
                        batch = windows[start_i : start_i + bs]
                        if has_batch and len(batch) > 1:
                            frames = avatar.render_batch(batch)
                        else:
                            frames = [avatar.get_frame(w, force_lip=False) for w in batch]
                        _measure_lip_motion([last_rendered_frame] + frames)
                        for f_img in frames:
                            scaled, _, _ = _resize_frame_keep_hd(f_img, MUXED_MAX_DIM)
                            if scaled.shape[1] != out_w or scaled.shape[0] != out_h:
                                scaled = cv2.resize(scaled, (out_w, out_h), interpolation=cv2.INTER_AREA)
                            proc.stdin.write(scaled.tobytes())
                        if frames:
                            last_rendered_frame = frames[-1]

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
        ret = proc.wait(timeout=max(5.0, timeout_sec - (time.perf_counter() - t_lock)))
        if ret != 0 or not os.path.isfile(tmp_mp4) or os.path.getsize(tmp_mp4) <= 4096:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg mux thất bại (rc={ret}): {err_msg}")

        mux_s = time.perf_counter() - t_mux
        if start_frame is not None:
            os.replace(tmp_wav, str(out_path.parent / f"{stem}.wav"))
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
        if mp4_dur <= 0:  # nhiều bản FFmpeg gọn không kèm ffprobe
            cap = cv2.VideoCapture(out_mp4)
            mp4_dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / float(fps) if cap.isOpened() else -1.0
            cap.release()
        delta_ms = (mp4_dur - duration_sec) * 1000.0 if mp4_dur > 0 else 0.0
        if active_lip_frames == 0 and overall_rms > 0.005:
            logger.warning(
                f"[LipSync WARNING] Hình đứng yên suốt câu, không thấy khẩu hình thay đổi! "
                f"(avatar={avatar_id}, model={model_name}, rms={overall_rms:.4f})"
            )
        try:
            from server.model_weights import get_avatar_weight_tag
            weight_file = get_avatar_weight_tag(avatar)
        except Exception:
            weight_file = os.path.basename(str(getattr(avatar, "checkpoint_path", "") or model_name))
        tts_m = getattr(avatar, "_last_tts_metrics", None) or {}
        timing = getattr(avatar, "last_timing", None) or {}
        sent_enh = getattr(avatar, "sentence_enhancer", None)
        enhance_s = sent_enh.seconds if sent_enh is not None else 0.0
        enhancer_name = enhancer_status()["enhancer_name"] if sent_enh is not None and sent_enh.frames else "off"
        blend_only_s = timing.get("blend_s", 0.0)
        raw_txt = f"{tts_m['raw_s']:.3f}" if tts_m.get("raw_s") else "cache"
        avatar.last_sync_metrics = {
            "trimmed_s": round(duration_sec, 3), "wav_total_s": round(duration_sec, 3), "mp4_s": round(mp4_dur, 3),
            "delta_s": round(delta_ms / 1000.0, 4), "video_frames": n_frames, "mel_frames": mel_frames_count,
            "render_s": round(elapsed, 2), "max_mouth_diff": round(max_mouth_diff, 1),
            "inference_s": round(timing.get("inference_s", 0.0), 2), "enhance_s": round(enhance_s, 2), "enhance_wait_s": round(enhance_wait_s, 2), "enhancer_name": enhancer_name, "blend_s": round(blend_only_s, 2), "mux_s": round(mux_s, 2),
            "weight_file": weight_file, "model": model_name,
        }
        logger.info(
            f"[SYNC] Mux done {os.path.basename(out_mp4)} ({out_w}x{out_h}@{fps}fps CFR) | "
            f"sample_rate={sr}Hz, raw_wav_s={raw_txt}, trimmed_wav_s={duration_sec:.3f}, rms_db={20.0 * np.log10(max(overall_rms, 1e-6)):.1f}, "
            f"model_used={model_name}, weight_file={weight_file}, mel_frames={mel_frames_count}, video_frames={n_frames}, "
            f"audio_lip_offset={offset_frames:+d}, duration_wav={duration_sec:.3f}s, duration_mp4={mp4_dur:.3f}s, "
            f"delta_s={delta_ms / 1000.0:+.4f}s, active_lip={active_lip_frames}/{n_frames}, max_mouth_diff={max_mouth_diff:.1f} (vùng môi), "
            f"inference_s={timing.get('inference_s', 0.0):.2f}, enhance_s={enhance_s:.2f}, enhancer_name={enhancer_name}, blend_s={blend_only_s:.2f}, mux_s={mux_s:.2f}, render_time_s={elapsed:.2f}s"
        )
        if model_name == "ultralight":
            mel_frames_count = int((getattr(avatar, "last_hubert", None) or {}).get("hubert_len", 0))
        pad_lr = {"wav2lip": "mel 16 bước (100+100ms)", "ultralight": "8+8 bước HuBERT", "musetalk": "2+2 khung Whisper"}.get(model_name, "-")
        shift = "miệng sớm hơn" if total_offset_ms > 0 else "miệng trễ hơn" if total_offset_ms < 0 else "không dịch"
        logger.info(
            f"[{model_name.upper()}_SYNC] avatar_id={avatar_id} | trimmed_wav_s={duration_sec:.3f} | sr_in={sr} | sr_feat=16000 | "
            f"feat_len={mel_frames_count} ({mel_frames_count / max(duration_sec, 1e-6):.1f}/s) | video_frames={n_frames} | pad_lr={pad_lr} | "
            f"offset_frames={offset_frames:+d} ({total_offset_ms:+.0f}ms, {shift}) | mp4_s={mp4_dur:.3f} | delta_s={delta_ms / 1000.0:+.4f}"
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
        if hasattr(avatar, "end_sentence"):
            avatar.end_sentence()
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


async def _render_with_timeout(
    avatar, pcm, out_mp4: str, fps: int = MUXED_FPS, is_last: bool = False, is_first: bool = False,
    sample_rate: int = MUXED_SAMPLE_RATE, variant: int = 0, start_frame: int | None = None, quiet_edges: tuple[float, float] = (9.0, 9.0),
) -> str:
    """
    Dựng .mp4 trên luồng phụ, tối đa CHUNK_TIMEOUT_SEC giây. Quá hạn thì chính luồng dựng tự dừng ở lô kế tiếp
    và nhả khóa, nên câu sau không bị kẹt theo.
    """
    cancel = threading.Event()
    try:
        return await asyncio.to_thread(
            render_muxed_mp4_sync, avatar, pcm, out_mp4, fps, 0, is_last, is_first, CHUNK_TIMEOUT_SEC, cancel, sample_rate, variant,
            start_frame, quiet_edges,
        )
    except asyncio.CancelledError:
        cancel.set()
        raise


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
        pcm, used_engine = await synth_coro_factory()
        await _render_with_timeout(avatar, pcm, out_mp4, fps)
        dur = round(float(len(pcm)) / MUXED_SAMPLE_RATE, 2)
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
        if spec.get("still_wanted"):
            _WANTED[cid] = spec["still_wanted"]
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
        global _ACTIVE_JOBS
        _ACTIVE_JOBS += 1
        try:
            await _run_queue()
        finally:
            _ACTIVE_JOBS -= 1

    async def _run_queue():
        async with _BG_QUEUE_LOCK:
            for spec, fut in pending_items:
                cid = spec["chunk_id"]
                if fut.done():
                    continue
                try:
                    if not _WANTED.get(cid, lambda: True)():
                        logger.info(f"[SYNC] Bỏ qua câu {cid[:8]}: người dùng đã ngắt lời hoặc gửi đoạn mới")
                        _CHUNK_ERRORS[cid] = "Câu này bị ngắt lời trước khi dựng xong, hãy gửi lại văn bản."
                        fut.set_result("")
                        continue
                    cached = get_cached_mp4(cid)
                    if cached:
                        fut.set_result(cached)
                        continue
                    out_mp4 = _chunk_mp4_path(cid)
                    logger.info(f"[SYNC] Start TTS clone chunk={cid[:8]} text='{spec.get('text', '')[:50]}'")
                    t_chunk = time.perf_counter()
                    pcm, _eng = await asyncio.wait_for(spec["synth_coro_factory"](), timeout=CHUNK_TIMEOUT_SEC)
                    tts_s = time.perf_counter() - t_chunk
                    pcm_f = np.asarray(pcm, dtype=np.float32) / 32768.0
                    c_rms = float(np.sqrt(np.mean(pcm_f ** 2))) if pcm_f.size else 0.0
                    c_db = 20.0 * float(np.log10(max(c_rms, 1e-6)))
                    logger.info(
                        f"[SYNC] TTS ready chunk={cid[:8]} engine={_eng} duration_wav={pcm_f.size / MUXED_SAMPLE_RATE:.3f}s "
                        f"sample_rate={MUXED_SAMPLE_RATE}Hz rms_db={c_db:.1f}dB tts_s={tts_s:.2f}"
                    )
                    from tts.local_vixtts import get_last_tts_metrics

                    spec["avatar"]._last_tts_metrics = get_last_tts_metrics() if "xtts" in str(_eng) and "cache" not in str(_eng) else {}
                    await _render_with_timeout(
                        spec["avatar"], pcm, out_mp4, spec.get("fps", MUXED_FPS),
                        bool(spec.get("is_last_chunk", False)), bool(spec.get("is_first_chunk", False)),
                        variant=int(spec.get("index", 0)),
                    )
                    total_s = time.perf_counter() - t_chunk
                    if "cache" not in str(_eng):
                        _note_chunk_seconds(getattr(spec["avatar"], "model_name", ""), total_s)
                    m = getattr(spec["avatar"], "last_sync_metrics", None) or {}
                    log_render_timing(spec["avatar"], tts_s, total_s, pcm_f.size / MUXED_SAMPLE_RATE)
                    logger.info(
                        f"[SYNC] Câu xong {cid[:8]} tts_s={tts_s:.2f} inference_s={m.get('inference_s', 0)} "
                        f"enhance_s={m.get('enhance_s', 0)} blend_s={m.get('blend_s', 0)} mux_s={m.get('mux_s', 0)} total_s={total_s:.2f}"
                    )
                    if not fut.done():
                        fut.set_result(out_mp4)
                except (asyncio.TimeoutError, TimeoutError) as exc:
                    err_msg = f"Câu này dựng quá thời gian cho phép. {exc}".strip()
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
                    _WANTED.pop(cid, None)
                    if _INFLIGHT_FUTURES.get(cid) is fut:
                        _INFLIGHT_FUTURES.pop(cid, None)

    loop.create_task(_worker())


def log_render_timing(avatar, tts_s: float, total_s: float, audio_s: float) -> dict:
    """Dòng [RENDER_TIMING] sau mỗi câu: từng khâu chạy ở thiết bị nào, mất bao lâu. Làm nét chạy gối với suy luận nên tổng nhỏ hơn cộng dồn."""
    from tts.local_vixtts import get_status as tts_status

    m = getattr(avatar, "last_sync_metrics", None) or {}
    enc = video_encoder_args()
    row = {
        "model": getattr(avatar, "model_name", ""), "audio_s": round(audio_s, 2),
        "tts_device": str(tts_status().get("device") or "-"), "tts_s": round(tts_s, 2),
        "lipsync_device": str(getattr(avatar, "device", "-")), "infer_s": m.get("inference_s", 0), "blend_s": m.get("blend_s", 0),
        "enhancer_provider": str(enhancer_status().get("device") or "off"), "enhance_s": m.get("enhance_s", 0),
        "ffmpeg_encoder": enc[enc.index("-c:v") + 1], "mux_s": m.get("mux_s", 0), "total_s": round(total_s, 2),
    }
    logger.info("[RENDER_TIMING] " + " ".join(f"{k}={v}" for k, v in row.items()))
    return row


# ---------- Phiên phát liền mạch: dựng đủ N câu rồi ghép thành một video ----------

PAUSE_FRAMES = 5  # 200 ms giữa hai câu lớn, miệng khép, nền vẫn chuyển động. Các vế của cùng một câu dài nối liền, không nghỉ
LEAD_QUIET_S = 0.04  # khoảng lặng đầu câu sau khi cắt viền (utils/audio.py)
TAIL_QUIET_S = 0.09
_SESSIONS: dict[str, dict] = {}


def session_key(segment_ids: list[str]) -> str:
    return hashlib.sha1("|".join([RENDER_VERSION, str(PAUSE_FRAMES), *segment_ids]).encode("utf-8")).hexdigest()[:24]


def session_mp4_path(key: str, part: int = 0) -> Path:
    return Path(MUXED_CACHE_DIR).resolve() / (f"session_{key}_part{int(part)}.mp4" if part else f"session_{key}.mp4")


def _pad_to_frames(pcm: np.ndarray, pause_frames: int) -> np.ndarray:
    """Đệm lặng cho tròn khung hình (960 mẫu ở 24 kHz) rồi thêm quãng nghỉ, nhờ vậy nối bao nhiêu câu cũng không trôi tiếng."""
    step = MUXED_SAMPLE_RATE // MUXED_FPS
    x = np.asarray(pcm, dtype=np.int16).reshape(-1)
    n = int(np.ceil(x.size / step)) + int(pause_frames)
    return np.pad(x, (0, n * step - x.size))


def _read_segment_pcm(seg_id: str) -> np.ndarray | None:
    path = Path(_chunk_mp4_path(seg_id)).with_suffix(".wav")
    if not get_cached_mp4(seg_id) or not path.is_file():
        return None
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), np.int16)


def probe_av(path: Path | str) -> dict:
    """Số khung, thời lượng hình và tiếng thật sự giải mã được (PyAV, máy không kèm ffprobe)."""
    import av as pyav

    with pyav.open(str(path)) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        v_frames = a_samples = 0
        last = first = None
        gaps = 0
        for pkt in c.demux(v, a):
            for fr in pkt.decode():
                if isinstance(fr, pyav.VideoFrame):
                    t = float(fr.pts * v.time_base)
                    first = t if first is None else first
                    gaps += int(last is not None and abs(t - last - 1.0 / MUXED_FPS) > 0.002)
                    last, v_frames = t, v_frames + 1
                else:
                    a_samples += fr.samples
        a_dur = float(a.duration * a.time_base) if a.duration else a_samples / a.rate
        return {"frames": v_frames, "video_s": v_frames / MUXED_FPS, "audio_s": a_dur, "start_s": first or 0.0, "gaps": gaps,
                "rate": a.rate, "channels": a.channels, "pix_fmt": v.codec_context.pix_fmt, "av_diff_s": abs(v_frames / MUXED_FPS - a_dur)}


def join_segments(seg_ids: list[str], out: Path) -> dict:
    """Nối hình bằng cách chép nguyên luồng H.264, tiếng mã hóa một lần từ một tệp WAV duy nhất nên không có khe hở ở chỗ nối."""
    ffmpeg_bin = ensure_ffmpeg_on_path()
    pcm = [_read_segment_pcm(s) for s in seg_ids]
    if any(p is None for p in pcm):
        raise RuntimeError("Thiếu đoạn đã dựng, hãy gửi lại văn bản.")
    master = np.concatenate(pcm)
    tag = f"{out.stem}_{os.getpid()}_{threading.get_ident()}"
    wav, lst, tmp = (out.parent / f"{tag}{ext}" for ext in ("_tmp.wav", "_list.tmp", "_tmp.mp4"))
    try:
        _write_pcm_wav(master, str(wav), MUXED_SAMPLE_RATE)
        lst.write_text("".join(f"file '{Path(_chunk_mp4_path(s)).name}'\nduration {p.size / MUXED_SAMPLE_RATE:.3f}\n" for s, p in zip(seg_ids, pcm)), encoding="utf-8")
        r = subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", "aresample=async=1:first_pts=0", "-c:a", "aac", "-b:a", "128k",
             "-ar", str(MUXED_SAMPLE_RATE), "-ac", "1", "-movflags", "+faststart", str(tmp)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        if r.returncode or not tmp.is_file():
            raise RuntimeError(f"Ghép video thất bại: {r.stderr.strip()[:300]}")
        info = probe_av(tmp)
        want = master.size * MUXED_FPS // MUXED_SAMPLE_RATE
        if info["frames"] != want or info["gaps"] or info["av_diff_s"] > 0.04 or abs(info["start_s"]) > 0.005:
            raise RuntimeError(f"Video ghép bị lệch: {info['frames']}/{want} khung, {info['gaps']} chỗ hở, hình và tiếng lệch {info['av_diff_s']:.3f}s, hình bắt đầu ở {info['start_s']:.3f}s")
        os.replace(tmp, out)
        return info
    finally:
        for p in (wav, lst, tmp):
            p.unlink(missing_ok=True)


def session_status(key: str) -> dict:
    """Tiến độ thật của phiên. eta_s tính theo tốc độ các câu vừa dựng xong trong chính phiên này (theo số chữ), chưa có số đo thì None."""
    import json

    final = session_mp4_path(key)
    st = _SESSIONS.get(key)
    if st is None:
        side = final.with_suffix(".json")
        if final.is_file() and side.is_file():
            return {**json.loads(side.read_text(encoding="utf-8")), "state": "ready", "eta_s": 0}
        return {"state": "missing", "error": "Phiên này không còn, hãy gửi lại văn bản."}
    out = {k: v for k, v in st.items() if not k.startswith("_")}
    if st["state"] == "rendering":
        texts = st["_texts"]
        chars = sum(len(t) for t in texts[st["done"]:])
        rate = st["_secs"] / st["_chars"] if st["_chars"] else average_chunk_seconds(st["model"]) / 60.0
        out["eta_s"] = max(1, round(rate * chars - (time.perf_counter() - st["_t_step"]))) if rate else None
        out["avg_chunk_s"] = round(st["_secs"] / st["_n"], 1) if st["_n"] else average_chunk_seconds(st["model"])
    return out


def start_session(key: str, avatar, sentences: list[tuple[str, bool]], seg_id: Callable[..., str],
                  synth: Callable[[str], Callable[[], Awaitable[tuple[np.ndarray, str]]]], still_wanted: Callable[[], bool]) -> None:
    """Dựng tuần tự mọi câu trên nền rồi ghép. Gọi lại cùng nội dung khi đang dựng thì dùng tiếp phiên đó."""
    final = session_mp4_path(key)
    if final.is_file() and final.with_suffix(".json").is_file():
        _SESSIONS.pop(key, None)
        return
    old = _SESSIONS.get(key)
    if old is not None and old["state"] == "rendering":
        old["_wanted"] = still_wanted
        return
    while len(_SESSIONS) >= 12:
        _SESSIONS.pop(next(iter(_SESSIONS)))
    st = _SESSIONS[key] = {
        "state": "rendering", "model": str(getattr(avatar, "model_name", "")), "total": len(sentences), "done": 0, "error": "", "subtitles": [],
        "duration": 0.0, "avg_chunk_s": 0.0, "eta_s": None, "_texts": [t for t, _ in sentences], "_secs": 0.0, "_chars": 0, "_n": 0,
        "_t_step": time.perf_counter(), "_wanted": still_wanted, "_segs": [], "_part": None,
    }
    asyncio.get_running_loop().create_task(_run_session(key, st, avatar, sentences, seg_id, synth))


async def _run_session(key: str, st: dict, avatar, sentences, seg_id, synth) -> None:
    global _ACTIVE_JOBS
    import json

    _ACTIVE_JOBS += 1
    ahead: asyncio.Task | None = None  # giọng của câu kế tiếp, tạo sẵn trong lúc đang dựng hình câu này

    async def timed_synth(text: str):
        t0 = time.perf_counter()
        pcm, eng = await asyncio.wait_for(synth(text)(), timeout=CHUNK_TIMEOUT_SEC)
        return pcm, eng, time.perf_counter() - t0

    try:
        async with _BG_QUEUE_LOCK:
            frame, subs, total = 0, [], len(sentences)
            before = 9.0
            t_all = st["_t_step"] = time.perf_counter()
            for i, (text, ends) in enumerate(sentences):
                if not st["_wanted"]():
                    st.update(state="cancelled", error="Đã dừng vì có đoạn mới hoặc bạn bấm ngắt lời.")
                    return
                last = i == total - 1
                pause = PAUSE_FRAMES if ends and not last else 0
                after = 9.0 if last else LEAD_QUIET_S
                cid = seg_id(text, frame, pause, before, after)
                t0 = st["_t_step"] = time.perf_counter()
                pcm = await asyncio.to_thread(_read_segment_pcm, cid)
                if pcm is None:
                    for attempt in (1, 2):
                        try:
                            task, ahead = ahead or asyncio.create_task(timed_synth(text)), None
                            raw, eng, tts_s = await task
                            pcm = _pad_to_frames(raw, pause)
                            # MuseTalk và giọng đọc cùng chạy sẽ vượt 8 GB, khi đó để giọng câu sau lại
                            if not last and st["model"] != "musetalk":
                                ahead = asyncio.create_task(timed_synth(sentences[i + 1][0]))
                            await _render_with_timeout(avatar, pcm, _chunk_mp4_path(cid), variant=i, start_frame=frame, quiet_edges=(before, after))
                            break
                        except Exception as exc:
                            logger.warning(f"[SESSION] Câu {i + 1}/{total} lỗi lần {attempt}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                            if ahead is not None:
                                ahead.cancel()
                                ahead = None
                            if attempt == 2:
                                raise RuntimeError(f"Câu {i + 1} dựng không được: {exc}") from exc
                    took = time.perf_counter() - t0
                    st["_secs"], st["_chars"], st["_n"] = st["_secs"] + took, st["_chars"] + len(text), st["_n"] + 1
                    _note_chunk_seconds(st["model"], took)
                    log_render_timing(avatar, tts_s, took, pcm.size / MUXED_SAMPLE_RATE)
                n = pcm.size * MUXED_FPS // MUXED_SAMPLE_RATE
                subs.append({"idx": i, "text": text, "start": round(frame / MUXED_FPS, 3), "end": round((frame + n - pause) / MUXED_FPS, 3)})
                frame += n
                before = TAIL_QUIET_S + pause / MUXED_FPS
                st["_segs"].append(cid)
                st["_t_step"] = time.perf_counter()
                st.update(done=i + 1, subtitles=list(subs), duration=round(frame / MUXED_FPS, 3))
            st["state"] = "joining"
            final = session_mp4_path(key)
            info = await asyncio.to_thread(join_segments, st["_segs"], final)
            meta = {"model": st["model"], "total": total, "done": total, "error": "", "subtitles": subs, "duration": info["video_s"],
                    "avg_chunk_s": round(st["_secs"] / st["_n"], 1) if st["_n"] else 0.0}
            final.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            logger.info(f"[SESSION] Xong {final.name}: {total} câu, {info['frames']} khung, hình {info['video_s']:.3f}s, tiếng {info['audio_s']:.3f}s, "
                        f"lệch {info['av_diff_s']:.3f}s, dựng {time.perf_counter() - t_all:.1f}s")
            st.update(meta, state="ready", eta_s=0)
    except Exception as exc:
        logger.error(f"[SESSION] {key[:8]} dừng: {exc}")
        st.update(state="error", error=str(exc))
    finally:
        if ahead is not None:
            ahead.cancel()
        _ACTIVE_JOBS -= 1


async def session_video(key: str, part: int = 0) -> Path | None:
    """Tệp để phát: video cả phiên, hoặc phần ghép từ `part` câu đầu đã xong (nút Phát tạm phần đã xong)."""
    path = session_mp4_path(key, part)
    if path.is_file():
        return path
    st = _SESSIONS.get(key)
    if not part or st is None or len(st["_segs"]) < part:
        return None
    await asyncio.to_thread(join_segments, st["_segs"][:part], path)
    return path


async def wait_for_chunk(chunk_id: str, timeout: float = 960.0) -> str | None:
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
    for key in [k for k, v in _SESSIONS.items() if v["state"] != "rendering"]:
        _SESSIONS.pop(key)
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
        orphan = low.endswith((".wav", ".json")) and not os.path.isfile(os.path.splitext(fp)[0] + ".mp4")
        if orphan or "_part" in low or low.endswith(("_tmp.mp4", "_tmp.wav", ".tmp.mp4", ".tmp.wav", ".tmp")):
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
