
_PENDING_AUDIO = {}
_LIVESTREAM_SCRIPTS = {}
_TTS_CACHE = {}
_SERVER_STARTED_AT = __import__("time").time()
_HUMAN_REQ_COUNT = 0

from server.avatar_preview import register_avatar_preview_routes
import hashlib
import os
import time as _time
import traceback
import urllib.parse
import uuid
import aiohttp
from aiohttp import web
from config import CONFIG
from registry import TTS_REGISTRY
import tts  # noqa: F401 - đăng ký edge, xtts, sovits
from llm import LLMClient
from server.webrtc import handle_offer
from server.session_manager import session_manager
from server.admin_db import admin_db
from server.asr_server import setup_asr_routes
from server.avatar_routes import setup_avatar_routes
from server.livestream_store import (
    get_livestream_config,
    save_livestream_config,
    list_products,
    get_pinned_product,
    add_product,
    pin_product,
    delete_product,
    generate_sales_reply,
)
from streamout.rtmp import rtmp_streamer
from streamout.virtualcam import virtualcam_streamer
from server.muxed_renderer import (
    cleanup_muxed_cache,
    clear_muxed_cache,
    get_chunk_status,
    make_chunk_id,
    render_or_get_chunk,
    schedule_background_chunks,
    wait_for_chunk,
)
from utils.audio import decode_bytes_to_pcm16, extract_ref_wav_from_video, pcm16_to_wav_bytes
from utils.logger import get_logger

logger = get_logger("Routes")

tts_engine_name = CONFIG.get("tts", {}).get("engine", "edge")
tts_voice = CONFIG.get("tts", {}).get("voice", "vi-VN-HoaiMyNeural")
edge_fallback_engine = TTS_REGISTRY.get("edge")(voice="vi-VN-HoaiMyNeural")
try:
    tts_cls = TTS_REGISTRY.get(tts_engine_name)
except KeyError:
    tts_cls = TTS_REGISTRY.get("edge")
if tts_cls.__name__ == "EdgeTTS" and (not tts_voice or tts_voice.endswith(".wav") or "/" in tts_voice or "\\" in tts_voice):
    tts_voice = "vi-VN-HoaiMyNeural"
tts_engine = tts_cls(voice=tts_voice)
llm_client = LLMClient()


_SILENT_IDLE_WAV: bytes | None = None


def _get_silent_idle_wav() -> bytes:
    """Trả về WAV 0.1s 48kHz mono hợp lệ để /audio_feed luôn trả 200 OK khi phiên vừa khởi tạo."""
    global _SILENT_IDLE_WAV
    if _SILENT_IDLE_WAV is None:
        import numpy as _np

        _SILENT_IDLE_WAV = pcm16_to_wav_bytes(_np.zeros(4800, dtype=_np.int16), sample_rate=48000)
    return _SILENT_IDLE_WAV


def _is_valid_audio_header(data: bytes) -> bool:
    """Kiểm tra header WAV (RIFF..WAVE) hoặc MP3 (ID3 / MPEG frame sync) và dung lượng > 256 bytes."""
    if not data or len(data) <= 256:
        return False
    if data[:4] == b"RIFF" and len(data) >= 12 and data[8:12] == b"WAVE":
        return True
    if data[:3] == b"ID3":
        return True
    if data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return True
    return False


def _ensure_playable_audio(audio_bytes: bytes, pcm_48k, content_type: str = "audio/wav") -> tuple[bytes, str]:
    """Đảm bảo dữ liệu âm thanh trả về trình duyệt luôn có header hợp lệ và > 256 bytes."""
    if _is_valid_audio_header(audio_bytes):
        return audio_bytes, (content_type or "audio/wav")
    if pcm_48k is not None and len(pcm_48k) > 0:
        wav_bytes = pcm16_to_wav_bytes(pcm_48k, sample_rate=48000)
        return wav_bytes, "audio/wav"
    return _get_silent_idle_wav(), "audio/wav"


def _serve_audio_with_range(request: web.Request, data: bytes, content_type: str, extra_headers: dict | None = None) -> web.Response:
    """Trả dữ liệu âm thanh chuẩn hỗ trợ HTTP Range (206 Partial Content) + CORS đầy đủ cho Chrome/Edge."""
    total = len(data)
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-store",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Expose-Headers": "Content-Length, Content-Range, X-Audio-State, X-TTS-Engine",
    }
    if extra_headers:
        headers.update(extra_headers)

    range_hdr = (request.headers.get("Range") or "").strip()
    if range_hdr.startswith("bytes="):
        spec = range_hdr[6:].split(",", 1)[0].strip()
        if "-" in spec:
            start_s, end_s = spec.split("-", 1)
            try:
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else total - 1
            except ValueError:
                start, end = 0, total - 1
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            chunk = data[start : end + 1]
            headers["Content-Range"] = f"bytes {start}-{end}/{total}"
            headers["Content-Length"] = str(len(chunk))
            return web.Response(status=206, body=chunk, content_type=content_type, headers=headers)

    headers["Content-Length"] = str(total)
    return web.Response(status=200, body=data, content_type=content_type, headers=headers)


async def audio_feed(request: web.Request) -> web.Response:
    """Endpoint HTTP chuyên dụng trả về âm thanh WAV/MP3 cho phiên khi chuyển sang /video_feed."""
    if request.method == "OPTIONS":
        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, OPTIONS",
                "Access-Control-Allow-Headers": "Range, Content-Type",
            },
        )
    sid = (request.query.get("sessionid") or request.query.get("session_id") or "").strip()
    if sid:
        session_manager.touch(sid)
    item = _PENDING_AUDIO.get(sid) if sid else None
    if not item:
        idle_wav = _get_silent_idle_wav()
        return _serve_audio_with_range(
            request,
            idle_wav,
            "audio/wav",
            extra_headers={"X-Audio-State": "idle", "X-TTS-Engine": "idle"},
        )
    if isinstance(item, dict):
        raw_bytes = item.get("bytes") or b""
        ctype = item.get("content_type") or "audio/wav"
        pcm_arr = item.get("pcm")
        eng = str(item.get("engine") or "")
    else:
        raw_bytes, ctype = item
        pcm_arr = None
        eng = ""
    safe_bytes, safe_ctype = _ensure_playable_audio(raw_bytes, pcm_arr, ctype)
    state_hdr = str(item.get("state") or "ready") if isinstance(item, dict) else "ready"
    if state_hdr == "ready":
        logger.info(
            f"[AudioFeed] sid={sid} bytes={len(safe_bytes)} content_type={safe_ctype} state={state_hdr} engine={eng}"
        )
    return _serve_audio_with_range(
        request,
        safe_bytes,
        safe_ctype,
        extra_headers={"X-Audio-State": state_hdr, "X-TTS-Engine": eng},
    )


def _ensure_avatar_ref_voice_wav(avatar_id: str) -> tuple[bool, str, str]:
    """Tự kiểm tra & sửa lại ref_voice.wav (24000Hz, 1ch, PCM WAV) bằng FFmpeg nếu thiếu hoặc sai định dạng."""
    import shutil as _shutil
    import subprocess as _sp

    aid = (avatar_id or "").strip()
    if not aid:
        return False, "", "avatar_id trống"
    avatar_dir = os.path.join("data", "avatars", aid)
    ref_voice_path = os.path.join(avatar_dir, "ref_voice.wav")
    ok, info = _validate_wav_file(ref_voice_path)
    if ok:
        return True, ref_voice_path, info

    ffmpeg_bin = _shutil.which("ffmpeg")
    sources = [os.path.join(avatar_dir, "source.mp4"), os.path.join(avatar_dir, "ref.wav")]
    for src in sources:
        if not os.path.isfile(src):
            continue
        os.makedirs(avatar_dir, exist_ok=True)
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", src, "-vn", "-t", "9.5",
                "-af", "highpass=f=80,lowpass=f=11000,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", ref_voice_path,
            ]
            try:
                proc = _sp.run(cmd, capture_output=True, text=True, timeout=45)
                if proc.returncode == 0:
                    ok2, info2 = _validate_wav_file(ref_voice_path)
                    if ok2:
                        logger.info(f"[RefVoice AutoHeal] Đã tách lại {ref_voice_path} từ {os.path.basename(src)}: {info2}")
                        return True, ref_voice_path, info2
            except Exception as exc:
                logger.warning(f"[RefVoice AutoHeal] FFmpeg lỗi cho '{aid}': {exc}")
        if extract_ref_wav_from_video(src, ref_voice_path, sample_rate=24000, max_sec=9.5):
            ok2, info2 = _validate_wav_file(ref_voice_path)
            if ok2:
                logger.info(f"[RefVoice AutoHeal] Đã tách lại (PyAV) {ref_voice_path}: {info2}")
                return True, ref_voice_path, info2

    return False, ref_voice_path, info


def _validate_wav_file(path: str) -> tuple[bool, str]:
    """Kiểm tra file giọng mẫu .wav tồn tại, đủ kích thước và đúng định dạng PCM WAV."""
    if not path or not os.path.isfile(path):
        return False, f"không tìm thấy file '{path}'"
    size = os.path.getsize(path)
    if size < 1024:
        return False, f"file '{path}' quá nhỏ ({size} bytes)"
    try:
        import wave

        with wave.open(path, "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
        if sr not in (8000, 16000, 22050, 24000, 32000, 44100, 48000) or n_frames < sr // 4:
            return False, f"file '{path}' sai thông số WAV (sr={sr}, ch={ch}, frames={n_frames})"
        return True, f"OK ({sr}Hz, {ch}ch, {n_frames / float(sr):.1f}s)"
    except Exception as exc:
        return False, f"file '{path}' lỗi đọc WAV: {exc}"


def _resolve_avatar_ref_wav(avatar_id: str, voice: str = "") -> str:
    v = (voice or "").strip()
    if v and v.lower().endswith(".wav") and os.path.isfile(v):
        return v
    if avatar_id:
        for fname in ("ref_voice.wav", "ref.wav"):
            ref = os.path.join("data", "avatars", avatar_id, fname)
            if os.path.isfile(ref):
                return ref
        ref_default = os.path.join("data", "avatars", avatar_id, "ref.wav")
        vid = os.path.join("data", "avatars", avatar_id, "source.mp4")
        if os.path.isfile(vid) and extract_ref_wav_from_video(vid, ref_default):
            return ref_default
    cfg_ref = str((CONFIG.get("tts", {}) or {}).get("ref_file") or "").strip()
    if cfg_ref and os.path.isfile(cfg_ref):
        return cfg_ref
    return ""


def _resolve_avatar_ref_text(avatar_id: str, ref_wav: str = "", explicit_text: str = "") -> str:
    txt = (explicit_text or "").strip()
    if txt:
        return txt
    if ref_wav and os.path.isfile(ref_wav):
        base = os.path.splitext(ref_wav)[0] + ".txt"
        if os.path.isfile(base):
            try:
                return open(base, "r", encoding="utf-8").read().strip()
            except Exception:
                pass
    if avatar_id:
        for fname in ("ref_text.txt", "ref_voice.txt", "ref.txt"):
            p = os.path.join("data", "avatars", avatar_id, fname)
            if os.path.isfile(p):
                try:
                    content = open(p, "r", encoding="utf-8").read().strip()
                    if content:
                        return content
                except Exception:
                    pass
    return str((CONFIG.get("tts", {}) or {}).get("ref_text") or "").strip()


async def _synthesize_google_tts_mp3(text: str, lang: str = "vi") -> bytes:
    """Kênh dự phòng ổn định khi EdgeTTS bị giới hạn tốc độ hoặc rớt WebSocket."""
    from auto_tts_lang import detect_lang

    tl = lang if lang in ("vi", "en", "zh") else detect_lang(text)
    if tl == "zh":
        tl = "zh-CN"

    # Cắt câu tối đa ~180 ký tự theo chuẩn endpoint Google TTS
    parts = []
    buf = ""
    for word in text.split():
        if len(buf) + len(word) + 1 > 175 and buf:
            parts.append(buf.strip())
            buf = word
        else:
            buf = (buf + " " + word).strip()
    if buf:
        parts.append(buf)

    out = bytearray()
    timeout = aiohttp.ClientTimeout(total=12)
    headers = {"User-Agent": "Mozilla/5.0"}
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
        for seg in parts:
            q = urllib.parse.quote(seg)
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl={tl}&q={q}"
            async with session.get(url) as resp:
                if resp.status == 200:
                    out.extend(await resp.read())
    return bytes(out)


class VoiceCloningUnavailableError(RuntimeError):
    """Ném ra khi chế độ giọng thật (strict clone) không thể tổng hợp qua XTTS/Voice Cloning."""


async def _synthesize_edge_mp3(text: str, avatar_id: str = "", voice: str = "", lang: str = "auto") -> bytes:
    from auto_tts_lang import get_voice_for_text, split_text_by_lang, VOICE_MAP

    avatar_voices = _load_avatar_voices_map().get(avatar_id, {}) if avatar_id else {}
    explicit_edge_voice = voice if (voice and "Neural" in voice) else ""
    segments = split_text_by_lang(text) or [(lang if lang in VOICE_MAP else "vi", text)]

    async def _run(force_voice: str = "") -> bytes:
        buf = bytearray()
        for seg_lang, seg_txt in segments:
            if not seg_txt.strip():
                continue
            target_lang = lang if lang != "auto" else seg_lang
            use_voice = (
                force_voice
                or (explicit_edge_voice if (explicit_edge_voice and len(segments) == 1) else "")
                or avatar_voices.get(target_lang)
                or get_voice_for_text(seg_txt, target_lang)
            )
            comm = edge_tts.Communicate(seg_txt, use_voice)
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk.get("data", b""))
        return bytes(buf)

    data = b""
    last_err = None
    for attempt in range(2):
        try:
            # Không bao giờ tự đổi sang giọng nữ HoaiMyNeural nếu avatar đã cấu hình giọng riêng (VD: chinh -> NamMinhNeural)
            avatar_lang_voice = avatar_voices.get("vi") if avatar_voices else ""
            fallback_v = "" if (attempt == 0 or explicit_edge_voice or avatar_lang_voice) else "vi-VN-HoaiMyNeural"
            data = await _asyncio.wait_for(_run(force_voice=fallback_v), timeout=12.0)
            if data:
                return data
        except Exception as exc:
            last_err = exc
            await _asyncio.sleep(0.3)

    # Chỉ fallback Google TTS nếu được bật rõ ràng trong config.yaml (mặc định FALSE -> không nhảy giọng nam/nữ)
    if bool((CONFIG.get("tts", {}) or {}).get("allow_google_fallback", False)):
        try:
            g_data = await _synthesize_google_tts_mp3(text, lang=lang)
            if g_data:
                logger.info(f"EdgeTTS bận -> Google TTS ({len(g_data)} bytes).")
                return g_data
        except Exception as g_exc:
            logger.warning(f"Google TTS dự phòng lỗi: {g_exc}")

    if last_err is not None:
        raise last_err
    return data


def _tts_disk_cache_path(cache_key: tuple, ext: str) -> str:
    os.makedirs("data/tts_cache", exist_ok=True)
    digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()
    return os.path.join("data", "tts_cache", f"{digest}.{ext}")


def _voice_clone_cache_path(avatar_id: str, text: str, ref_wav: str = "") -> str:
    cache_dir = os.path.join("data", "tts_cache", "voice_clone")
    os.makedirs(cache_dir, exist_ok=True)
    norm_ref = os.path.abspath(ref_wav) if ref_wav else ""
    raw_key = f"{(avatar_id or '').strip().lower()}|{norm_ref}|{(text or '').strip()}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, f"{digest}.wav")


def _save_voice_clone_cache(avatar_id: str, text: str, wav_bytes: bytes, ref_wav: str = "") -> None:
    if not avatar_id or not text or not wav_bytes or len(wav_bytes) <= 256:
        return
    try:
        with open(_voice_clone_cache_path(avatar_id, text, ref_wav=ref_wav), "wb") as f:
            f.write(wav_bytes)
    except Exception:
        pass


async def _synthesize_for_avatar(
    text: str,
    avatar_id: str = "",
    voice: str = "",
    lang: str = "auto",
    ref_text: str = "",
    voice_mode: str = "clone",
) -> tuple[bytes, str, str]:
    """
    Tổng hợp giọng nói theo 2 chế độ rõ ràng:
    - voice_mode == "clone" (MẶC ĐỊNH · STRICT): bắt buộc dùng giọng thật data/avatars/<avatar_id>/ref_voice.wav
      qua Voice Cloning (viXTTS nội bộ trên cổng 8030 / SoVITS). TẮT hoàn toàn tự động fallback EdgeTTS / Google TTS.
    - voice_mode == "custom" (TÙY CHỌN): chỉ khi người dùng chủ động chọn giọng EdgeTTS hoặc tải file .wav khác.
    Trả về: (audio_bytes, content_type, engine_used)
    """
    tts_cfg = CONFIG.get("tts", {}) or {}
    cfg_engine = str(tts_cfg.get("engine") or "xtts").strip().lower()
    mode = (voice_mode or "clone").strip().lower()
    strict_clone = bool(tts_cfg.get("strict_voice_clone", True))
    explicit_wav = bool(voice and voice.strip().lower().endswith(".wav"))
    # === CHẾ ĐỘ 1 (MẶC ĐỊNH · STRICT): GIỌNG THẬT CỦA NHÂN VẬT (IN-PROCESS viXTTS TRÊN CỔNG 8030) ===
    use_clone_pipeline = (mode != "custom") or explicit_wav
    sovits_url = os.getenv("SOVITS_URL", "").strip() or (
        str(tts_cfg.get("sovits_url") or "").strip() if cfg_engine == "sovits" else ""
    )

    # === CHẾ ĐỘ 2 (TÙY CHỌN): NGƯỜI DÙNG CHỦ ĐỘNG CHỌN GIỌNG PRESET (EdgeTTS) ===
    if not use_clone_pipeline:
        cache_key = ("custom_edge", avatar_id, voice, lang, text)
        cached = _TTS_CACHE.get(cache_key)
        if cached is not None:
            return cached
        dp = _tts_disk_cache_path(cache_key, "mp3")
        if os.path.isfile(dp) and os.path.getsize(dp) > 256:
            with open(dp, "rb") as f:
                raw = f.read()
            res = (raw, "audio/mpeg", "edge_custom")
            _TTS_CACHE[cache_key] = res
            return res
        mp3_bytes = await _synthesize_edge_mp3(text, avatar_id=avatar_id, voice=voice, lang=lang)
        res = (mp3_bytes, "audio/mpeg", "edge_custom")
        if mp3_bytes:
            if len(_TTS_CACHE) > 128:
                _TTS_CACHE.clear()
            _TTS_CACHE[cache_key] = res
            try:
                with open(dp, "wb") as f:
                    f.write(mp3_bytes)
            except Exception:
                pass
        return res

    # === CHẾ ĐỘ 1 (MẶC ĐỊNH · STRICT): GIỌNG THẬT CỦA NHÂN VẬT (KHÔNG FALLBACK EdgeTTS / Google TTS) ===
    # Khi voice_mode == "clone", LUÔN khóa đúng data/avatars/<avatar_id>/ref_voice.wav (bỏ qua đường dẫn cũ của avatar khác)
    explicit_ref_override = voice if (mode == "custom" and explicit_wav) else ""
    ref_wav = _resolve_avatar_ref_wav(avatar_id, explicit_ref_override)
    ok_wav, wav_info = _validate_wav_file(ref_wav)
    if not ok_wav:
        msg = f"Nhân vật '{avatar_id}' chưa có file giọng thật hợp lệ ({wav_info})."
        logger.error(f"[VoiceCloning STRICT] {msg}")
        raise VoiceCloningUnavailableError(msg)

    resolved_ref_text = _resolve_avatar_ref_text(avatar_id, ref_wav=ref_wav, explicit_text=ref_text)
    cache_key = ("clone", avatar_id, os.path.abspath(ref_wav), lang, text, resolved_ref_text)
    cached = _TTS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Kiểm tra cache giọng thật bền vững theo hash (avatar_id + ref_voice + text)
    vc_path = _voice_clone_cache_path(avatar_id, text, ref_wav=ref_wav)
    if os.path.isfile(vc_path) and os.path.getsize(vc_path) > 256:
        try:
            with open(vc_path, "rb") as f:
                raw = f.read()
            if _is_valid_audio_header(raw):
                res = (raw, "audio/wav", "xtts_cache")
                if len(_TTS_CACHE) > 128:
                    _TTS_CACHE.clear()
                _TTS_CACHE[cache_key] = res
                return res
        except Exception:
            pass

    last_err = None

    # Ưu tiên SoVITS nếu người dùng chủ động chọn --tts sovits
    if cfg_engine == "sovits" and sovits_url:
        try:
            sovits_client = TTS_REGISTRY.get("sovits")(
                server_url=sovits_url,
                ref_audio_path=ref_wav,
                prompt_text=resolved_ref_text,
            )
            wav_bytes = await sovits_client.synthesize_bytes(text, voice=ref_wav)
            if wav_bytes and len(wav_bytes) > 256:
                res = (wav_bytes, "audio/wav", "sovits")
                _TTS_CACHE[cache_key] = res
                _save_voice_clone_cache(avatar_id, text, wav_bytes, ref_wav=ref_wav)
                return res
        except Exception as exc:
            last_err = exc
            logger.warning(f"[VoiceCloning STRICT] SoVITS ({sovits_url}) lỗi cho '{avatar_id}': {exc}")

    # Gọi trực tiếp viXTTS IN-PROCESS ngay bên trong cổng 8030 (không còn HTTP 8020/8091)
    try:
        from tts.local_vixtts import synthesize_wav_bytes

        wav_bytes = await _asyncio.to_thread(synthesize_wav_bytes, text, ref_wav, lang)
        if wav_bytes and len(wav_bytes) > 256:
            res = (wav_bytes, "audio/wav", "vixtts_inprocess")
            if len(_TTS_CACHE) > 128:
                _TTS_CACHE.clear()
            _TTS_CACHE[cache_key] = res
            _save_voice_clone_cache(avatar_id, text, wav_bytes, ref_wav=ref_wav)
            return res
        last_err = RuntimeError("viXTTS nội bộ trả về dữ liệu rỗng.")
    except Exception as exc:
        last_err = exc
        try:
            traceback.print_exc()
        except Exception:
            pass
        logger.error(
            f"[VoiceCloning STRICT] viXTTS nội bộ lỗi cho '{avatar_id}' (ref={ref_wav}, {wav_info}): {exc}\n{traceback.format_exc()}"
        )

    if strict_clone or mode == "clone":
        raise VoiceCloningUnavailableError(
            f"Lỗi Voice Cloning viXTTS nội bộ ({last_err}). "
            f"Đã TẮT tự động fallback sang EdgeTTS/Google TTS để giữ nguyên giọng thật của '{avatar_id}' ({ref_wav}). "
            f"Bạn có thể chủ động chuyển sang mục 'Đổi giọng khác' trên giao diện nếu muốn dùng giọng có sẵn."
        )

    mp3_bytes = await _synthesize_edge_mp3(text, avatar_id=avatar_id, voice=voice, lang=lang)
    return (mp3_bytes, "audio/mpeg", "edge")


async def index(request):
    return web.FileResponse("web/index.html")


async def avatars_page(request):
    return web.FileResponse("web/avatars.html")


async def admin_page(request):
    return web.FileResponse("web/admin.html")


async def dashboard_page(request):
    return web.FileResponse("web/admin.html")


async def tts_page(request):
    return web.FileResponse("web/tts/index.html")


async def virtualcam_page(request):
    return web.FileResponse("web/virtualcam.html")


async def offer(request):
    try:
        params = await request.json()
        aid = (params.get("avatar_id") or CONFIG.get("avatar", {}).get("default_id") or "chinh").strip()
        answer = await handle_offer(
            params["sdp"],
            params["type"],
            avatar_id=aid,
            model=params.get("model"),
            voice=params.get("voice") or tts_voice,
            session_id=params.get("sessionid"),
        )
        if isinstance(answer, dict):
            sid = (
                answer.get("sessionid")
                or answer.get("session_id")
                or answer.get("sid")
                or params.get("sessionid")
                or uuid.uuid4().hex[:8]
            )
            answer["sessionid"] = sid
            # Tự kiểm tra & tự tách lại ref_voice.wav nếu nhân vật thiếu/lỗi file giọng thật
            ok_ref, _ref_p, ref_info = await _asyncio.to_thread(_ensure_avatar_ref_voice_wav, aid)
            # Khởi tạo ngay bộ đệm âm thanh WAV hợp lệ cho sessionid mới (tránh tuyệt đối 404 / no supported sources)
            idle_wav = _get_silent_idle_wav()
            _PENDING_AUDIO[sid] = {
                "bytes": idle_wav,
                "content_type": "audio/wav",
                "pcm": None,
                "engine": "session_init",
                "avatar_id": aid,
                "state": "idle",
            }
            while len(_PENDING_AUDIO) > 16:
                _PENDING_AUDIO.pop(next(iter(_PENDING_AUDIO)), None)
            audio_url = f"/audio_feed?sessionid={urllib.parse.quote(sid)}&t={int(_time.time() * 1000)}"
            answer["avatar_id"] = aid
            answer["audio_url"] = audio_url
            answer["audio_ready"] = True
            answer["ref_voice_ok"] = ok_ref
            answer["ref_voice_info"] = ref_info
            logger.info(
                f"[SessionInit] sid={sid} avatar={aid} audio_url={audio_url} "
                f"audio_bytes={len(idle_wav)} ref_voice={ref_info}"
            )
        return web.json_response(answer)
    except FileNotFoundError as exc:
        logger.error(f"Thiếu file video avatar: {exc}")
        return web.json_response({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Lỗi xử lý /offer")
        return web.json_response({"error": str(exc)}, status=500)


_VI_SPLIT_CONJ = {"và", "nhưng", "rồi", "khi", "để", "nên", "vì", "hoặc", "hay"}


def _soft_split_by_conj(text_part: str, soft_words: int = 18) -> list[str]:
    import re as _re

    words = text_part.split()
    if len(words) <= soft_words:
        return [text_part]
    mid = len(words) // 2
    best_i = -1
    best_dist = 999
    for i in range(max(5, mid - 5), min(len(words) - 5, mid + 6)):
        tok = _re.sub(r"[^\w]", "", words[i]).lower()
        if tok in _VI_SPLIT_CONJ:
            d = abs(i - mid)
            if d < best_dist:
                best_dist = d
                best_i = i
    if best_i <= 0:
        return [text_part]
    left = " ".join(words[:best_i]).strip()
    right = " ".join(words[best_i:]).strip()
    out: list[str] = []
    if left:
        out.extend(_soft_split_by_conj(left, soft_words=soft_words))
    if right:
        out.extend(_soft_split_by_conj(right, soft_words=soft_words))
    return out or [text_part]


def _split_sentences(text: str, soft_words: int = 18, hard_words: int = 40) -> list[str]:
    """
    Cắt văn bản thành các câu tự nhiên ~10-18 từ (giữ liền mạch cụm từ như 'dường như chậm lại đôi chút'):
    - Tách theo `. ? ! ; : … 。！？；：`
    - Chỉ tách mềm theo `,` hoặc từ nối khi dài > 18 từ.
    """
    import re as _re

    cleaned = " ".join((text or "").replace("\r", "\n").splitlines()).strip()
    cleaned = _re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return []
    raw_parts = [p.strip() for p in _re.split(r"(?<=[.!?;:… 。！？；：])\s+", cleaned) if p.strip()]
    sentences: list[str] = []
    for part in raw_parts:
        words = part.split()
        if len(words) <= soft_words:
            sentences.append(part)
            continue
        comma_parts = [c.strip() for c in _re.split(r"(?<=[,，、])\s+", part) if c.strip()]
        if len(comma_parts) > 1:
            buf = ""
            for seg in comma_parts:
                cand = (buf + " " + seg).strip() if buf else seg
                if buf and len(cand.split()) > soft_words:
                    sentences.extend(_soft_split_by_conj(buf, soft_words=soft_words))
                    buf = seg
                else:
                    buf = cand
            if buf:
                sentences.extend(_soft_split_by_conj(buf, soft_words=soft_words))
        else:
            sentences.extend(_soft_split_by_conj(part, soft_words=soft_words))
    return sentences or [cleaned]


def _analyze_expression_audiotype(text: str) -> int:
    """Phân tích từ khóa & dấu câu để tự chọn biểu cảm/cử chỉ (0=tĩnh, 1=tự nhiên, 2=sôi nổi)."""
    t = (text or "").strip().lower()
    if not t:
        return 0
    lively_keywords = (
        "chốt đơn", "freeship", "giảm giá", "siêu sale", "ưu đãi", "tuyệt vời",
        "cảm ơn", "nhanh tay", "flash sale", "voucher", "deal", "hot", "wow",
        "miễn phí", "tặng kèm", "đặc biệt", "khuyến mãi", "xin chào",
    )
    if "!" in t or "！" in t or any(kw in t for kw in lively_keywords):
        return 2
    return 1


def cleanup_temp_media_files(
    max_cache_files: int = 150,
    max_cache_age_sec: int = 21600,
    max_rec_age_sec: int = 86400,
    max_clone_files: int = 300,
    max_clone_age_sec: int = 7 * 86400,
) -> dict:
    """Dọn dẹp định kỳ file tạm (.wav/.mp3/.mp4) và RAM cache để chạy ổn định liên tục 24/7."""
    import gc as _gc

    now = _time.time()
    removed_cache = 0
    removed_rec = 0

    cache_dir = "data/tts_cache"
    if os.path.isdir(cache_dir):
        files = []
        for fn in os.listdir(cache_dir):
            fp = os.path.join(cache_dir, fn)
            if os.path.isfile(fp) and fn.lower().endswith((".wav", ".mp3", ".tmp")):
                try:
                    files.append((os.path.getmtime(fp), fp))
                except OSError:
                    continue
        files.sort(key=lambda x: x[0], reverse=True)
        for idx, (mtime, fp) in enumerate(files):
            if idx >= max_cache_files or (now - mtime) > max_cache_age_sec:
                try:
                    os.remove(fp)
                    removed_cache += 1
                except OSError:
                    pass

    clone_dir = os.path.join(cache_dir, "voice_clone")
    if os.path.isdir(clone_dir):
        cfiles = []
        for fn in os.listdir(clone_dir):
            fp = os.path.join(clone_dir, fn)
            if os.path.isfile(fp) and fn.lower().endswith((".wav", ".tmp")):
                try:
                    cfiles.append((os.path.getmtime(fp), fp))
                except OSError:
                    continue
        cfiles.sort(key=lambda x: x[0], reverse=True)
        for idx, (mtime, fp) in enumerate(cfiles):
            if idx >= max_clone_files or (now - mtime) > max_clone_age_sec:
                try:
                    os.remove(fp)
                    removed_cache += 1
                except OSError:
                    pass

    rec_dir = "data/recordings"
    if os.path.isdir(rec_dir):
        for fn in os.listdir(rec_dir):
            fp = os.path.join(rec_dir, fn)
            if os.path.isfile(fp) and fn.lower().endswith((".mp4", ".tmp")):
                try:
                    if (now - os.path.getmtime(fp)) > max_rec_age_sec:
                        os.remove(fp)
                        removed_rec += 1
                except OSError:
                    pass

    while len(_TTS_CACHE) > 64:
        _TTS_CACHE.pop(next(iter(_TTS_CACHE)), None)
    while len(_PENDING_AUDIO) > 16:
        _PENDING_AUDIO.pop(next(iter(_PENDING_AUDIO)), None)

    removed_muxed = cleanup_muxed_cache()
    _gc.collect()
    return {
        "removed_cache_files": removed_cache,
        "removed_recordings": removed_rec,
        "removed_muxed_mp4": removed_muxed,
        "tts_cache_items": len(_TTS_CACHE),
        "pending_audio_items": len(_PENDING_AUDIO),
    }


async def human(request):
    import gc as _gc

    global _HUMAN_REQ_COUNT
    params = await request.json()
    session_id = params.get("sessionid")
    text = (params.get("text") or "").strip()
    mode = params.get("type", "echo")

    session = session_manager.get(session_id) if session_id else None
    if not text:
        return web.json_response({"error": "Thiếu nội dung"}, status=400)

    avatar_id_req = (params.get("avatar_id") or "").strip()
    if not session:
        # Chế độ mặc định Poster + Direct .mp4: KHÔNG bắt buộc mở WebRTC mới gửi được văn bản!
        import uuid as _uuid
        from server.webrtc import _get_or_create_avatar, _resolve_avatar_model, _resolve_avatar_video

        aid_new = avatar_id_req or str((CONFIG.get("avatar", {}) or {}).get("default_id") or "minhthu").strip()
        mdl_new = _resolve_avatar_model(aid_new, params.get("model"))
        vpath_new = _resolve_avatar_video(aid_new)
        fps_new = 25
        av_new = await _get_or_create_avatar(aid_new, mdl_new, vpath_new, fps_new)
        session_id = (session_id or _uuid.uuid4().hex[:8]).strip()
        voice_init = _resolve_avatar_ref_wav(aid_new, (params.get("voice") or params.get("ref_file") or "").strip())
        session_manager.register(
            sid=session_id,
            avatar_id=aid_new,
            model=mdl_new,
            voice=voice_init,
            transport="poster_mp4",
            pc=None,
            video_track=None,
            audio_track=None,
        )
        session = session_manager.get(session_id)
        if session is not None:
            session["avatar"] = av_new
            session["requested_model"] = mdl_new
    session_manager.touch(session_id)

    if params.get("interrupt") and session.get("audio_track"):
        session["audio_track"].clear()

    system_prompt = (params.get("system_prompt") or "").strip()
    reply = await llm_client.chat(text, system_prompt=system_prompt) if mode == "chat" else text
    avatar_id = (params.get("avatar_id") or session.get("avatar_id") or "").strip()
    voice = (params.get("voice") or params.get("ref_file") or session.get("voice") or "").strip()
    ref_text = (params.get("ref_text") or "").strip()
    voice_mode = str(params.get("voice_mode") or "clone").strip().lower()
    if voice_mode != "custom" and avatar_id:
        voice = _resolve_avatar_ref_wav(avatar_id, "")
        session["voice"] = voice
    defer_play = bool(params.get("defer_play", False))
    use_muxed = bool(params.get("muxed", True))
    should_trim = bool(CONFIG.get("tts", {}).get("trim_silence", True)) and (not defer_play)

    # Tự động liên kết biểu cảm (audiotype) theo từ khóa/dấu câu của câu trả lời
    auto_audiotype = _analyze_expression_audiotype(reply)
    session["audiotype"] = auto_audiotype
    vtrack = session.get("video_track")
    active_avatar = (
        vtrack.avatar
        if (vtrack is not None and hasattr(vtrack, "avatar"))
        else session.get("avatar")
    )
    if active_avatar is not None and hasattr(active_avatar, "set_audiotype"):
        try:
            active_avatar.set_audiotype(auto_audiotype)
        except Exception:
            pass

    audio_track = session.get("audio_track")
    if audio_track is not None and hasattr(audio_track, "clear"):
        audio_track.clear()

    # === CHẾ ĐỘ ĐÓNG GÓI ĐỒNG BỘ TỪNG CÂU (ASYNC NON-BLOCKING: trả 200 OK ngay, worker nền dựng cuốn chiếu) ===
    if use_muxed and active_avatar is not None:
        import numpy as _np

        avatar = active_avatar
        actual_model = str(getattr(avatar, "model_name", "wav2lip"))
        requested_model = str(params.get("model") or session.get("requested_model") or session.get("model") or actual_model).strip().lower()
        model_fallback_note = ""
        if requested_model and requested_model != actual_model.lower():
            model_fallback_note = f"Model yêu cầu '{requested_model}' khác model phiên '{actual_model}'."
        fps_cfg = 25
        voice_key = voice or _resolve_avatar_ref_wav(avatar_id, voice)

        # Kiểm tra nhanh (< 2ms) file giọng thật khi ở chế độ clone
        if voice_mode != "custom":
            ok_wav, wav_info = _validate_wav_file(voice_key)
            if not ok_wav:
                msg = f"Nhân vật '{avatar_id}' chưa có file giọng thật hợp lệ ({wav_info})."
                return web.json_response(
                    {"error": msg, "code": "VOICE_CLONING_UNAVAILABLE", "voice_mode": voice_mode},
                    status=503,
                )

        sentences = _split_sentences(reply, soft_words=16)
        if not sentences:
            sentences = [reply]
        logger.info(f"[SentenceSplit] count={len(sentences)} chunks={sentences}")

        def _make_synth_factory(sent_text: str):
            async def _factory():
                seg_bytes, _seg_ctype, seg_engine = await _synthesize_for_avatar(
                    sent_text,
                    avatar_id=avatar_id,
                    voice=voice,
                    ref_text=ref_text,
                    voice_mode=voice_mode,
                )
                seg_pcm = decode_bytes_to_pcm16(seg_bytes, target_rate=48000, trim_silence=True) if seg_bytes and len(seg_bytes) > 256 else _np.zeros(0, dtype=_np.int16)
                if seg_pcm is None or len(seg_pcm) == 0:
                    if voice_mode != "custom":
                        raise VoiceCloningUnavailableError(f"Không giải mã được âm thanh giọng thật cho '{avatar_id}'.")
                    seg_pcm = _np.zeros(24000, dtype=_np.int16)
                return seg_pcm, (seg_engine or "vixtts_inprocess")
            return _factory

        chunk_specs = []
        chunks_out = []
        try:
            from server.model_weights import get_avatar_weight_tag
            weight_tag = get_avatar_weight_tag(avatar)
        except Exception:
            weight_tag = actual_model
        for idx_s, sent_s in enumerate(sentences):
            is_last_chunk = (idx_s == len(sentences) - 1)
            cid = make_chunk_id(
                avatar_id,
                actual_model,
                sent_s,
                voice_key,
                fps=fps_cfg,
                tail_idle_crossfade=is_last_chunk,
                weight_name=weight_tag,
            )
            mp4_fp = os.path.join("data", "muxed_cache", f"{cid}.mp4")
            is_cached = os.path.isfile(mp4_fp) and os.path.getsize(mp4_fp) > 4096
            chunk_specs.append({
                "index": idx_s,
                "chunk_id": cid,
                "text": sent_s,
                "avatar": avatar,
                "fps": fps_cfg,
                "is_last_chunk": is_last_chunk,
                "synth_coro_factory": _make_synth_factory(sent_s),
            })
            chunks_out.append({
                "index": idx_s,
                "chunk_id": cid,
                "text": sent_s,
                "is_last_chunk": is_last_chunk,
                "video_url": f"/api/muxed_chunk/{cid}",
                "status_url": f"/api/muxed_chunk/{cid}/status",
                "ready": bool(is_cached),
                "cached": bool(is_cached),
            })

        # Đẩy TOÀN BỘ câu chưa cache sang worker nền -> trả HTTP 200 OK NGAY LẬP TỨC (0% Failed to fetch!)
        pending_specs = [sp for sp, co in zip(chunk_specs, chunks_out) if not co["cached"]]
        if pending_specs:
            schedule_background_chunks(pending_specs)

        cached_first = bool(chunks_out[0]["cached"])
        used_engine = "mp4_cache" if cached_first else ("vixtts_inprocess" if voice_mode != "custom" else "edge_custom")
        audio_feed_url = f"/audio_feed?sessionid={urllib.parse.quote(session_id)}&t={int(_time.time() * 1000)}"

        _HUMAN_REQ_COUNT += 1
        if _HUMAN_REQ_COUNT % 20 == 0:
            _gc.collect()

        hist = session.setdefault("history", [])
        if mode == "chat":
            hist.append({"role": "user", "content": text})
            hist.append({"role": "assistant", "content": reply})
            if len(hist) > 40:
                del hist[:-40]
        if hasattr(admin_db, "add_log"):
            try:
                admin_db.add_log(session_id, mode, text, reply)
            except Exception:
                pass

        logger.info(
            f"[POST /human ASYNC_MUXED] sid={session_id} avatar={avatar_id} "
            f"requested_model={requested_model} actual_model={actual_model} "
            f"engine={used_engine} chunks={len(chunks_out)} pending={len(pending_specs)} cached_first={cached_first}"
        )
        return web.json_response({
            "status": "ok",
            "mode": "muxed",
            "async_render": True,
            "sessionid": session_id,
            "reply": reply,
            "requested_model": requested_model,
            "model": actual_model,
            "model_fallback_note": model_fallback_note,
            "tts_engine": used_engine,
            "audiotype": auto_audiotype,
            "cached_first": cached_first,
            "audio_url": audio_feed_url,
            "chunks": chunks_out,
            "has_ref_audio": bool(_resolve_avatar_ref_wav(avatar_id, voice)),
        })

    sentences = _split_sentences(reply, soft_words=18)
    logger.info(f"[SentenceSplit] count={len(sentences)} chunks={sentences}")
    pcm_parts = []
    first_bytes = b""
    first_ctype = "audio/wav"
    used_engine = ""

    for s_idx, sent in enumerate(sentences):
        try:
            seg_bytes, seg_ctype, seg_engine = await _synthesize_for_avatar(
                sent,
                avatar_id=avatar_id,
                voice=voice,
                ref_text=ref_text,
                voice_mode=voice_mode,
            )
        except VoiceCloningUnavailableError as vc_exc:
            return web.json_response(
                {"error": str(vc_exc), "code": "VOICE_CLONING_UNAVAILABLE", "voice_mode": voice_mode},
                status=503,
            )
        except Exception as exc:
            if voice_mode != "custom":
                return web.json_response(
                    {"error": f"Lỗi tổng hợp giọng thật: {exc}", "code": "VOICE_CLONING_UNAVAILABLE", "voice_mode": voice_mode},
                    status=503,
                )
            logger.warning(f"[TTS custom] Lỗi tổng hợp câu {s_idx + 1}/{len(sentences)}: {exc}")
            seg_bytes, seg_ctype, seg_engine = b"", "audio/wav", "error"

        if not used_engine and seg_engine:
            used_engine = seg_engine
        if s_idx == 0:
            first_bytes, first_ctype = seg_bytes, seg_ctype

        seg_pcm = (
            decode_bytes_to_pcm16(seg_bytes, target_rate=48000, trim_silence=should_trim)
            if seg_bytes and len(seg_bytes) > 256
            else (await edge_fallback_engine.synthesize_pcm(sent, trim_silence=should_trim) if voice_mode == "custom" else None)
        )
        if seg_pcm is not None and len(seg_pcm) > 0:
            pcm_parts.append(seg_pcm)
            # Đẩy ngay từng câu vào luồng WebRTC (streaming giảm độ trễ câu đầu)
            if not defer_play and audio_track is not None and hasattr(audio_track, "put_pcm"):
                audio_track.put_pcm(seg_pcm)

    import numpy as _np

    pcm = _np.concatenate(pcm_parts) if pcm_parts else _np.zeros(0, dtype=_np.int16)

    # Ở chế độ /video_feed (defer_play=True): mồi sẵn đồng hồ phát để /video_feed ghép khẩu hình ngay,
    # sau đó tự khóa lại chính xác khi trình duyệt gọi /api/session_audio/{sid}/sync
    if defer_play and len(pcm) > 0 and audio_track is not None and hasattr(audio_track, "start_clock_playback"):
        audio_track.start_clock_playback(pcm, offset_sec=0.0, playback_rate=1.0)
    logger.info(
        f"[POST /human] sid={session_id} avatar={avatar_id} engine={used_engine} "
        f"pcm_sec={len(pcm) / 48000.0:.2f}s sentences={len(sentences)} mode={'video_feed' if defer_play else 'webrtc'}"
    )

    if len(sentences) == 1 and first_bytes and len(first_bytes) > 256:
        audio_bytes, content_type = first_bytes, first_ctype
    elif len(pcm) > 0:
        audio_bytes = pcm16_to_wav_bytes(pcm, sample_rate=48000)
        content_type = "audio/wav"
        used_engine = used_engine or "fallback_wav"
    else:
        audio_bytes, content_type = b"", "audio/wav"

    safe_bytes, safe_ctype = _ensure_playable_audio(audio_bytes, pcm, content_type)
    _PENDING_AUDIO[session_id] = {
        "bytes": safe_bytes,
        "content_type": safe_ctype,
        "pcm": pcm,
        "engine": used_engine,
    }
    while len(_PENDING_AUDIO) > 16:
        _PENDING_AUDIO.pop(next(iter(_PENDING_AUDIO)), None)
    audio_url = f"/audio_feed?sessionid={urllib.parse.quote(session_id)}&t={int(_time.time() * 1000)}"
    logger.info(
        f"[AudioCheck] sid={session_id} bytes={len(safe_bytes)} "
        f"valid_header={_is_valid_audio_header(safe_bytes)} content_type={safe_ctype}"
    )

    while len(_TTS_CACHE) > 64:
        _TTS_CACHE.pop(next(iter(_TTS_CACHE)), None)

    _HUMAN_REQ_COUNT += 1
    if _HUMAN_REQ_COUNT % 20 == 0:
        _gc.collect()

    hist = session.setdefault("history", [])
    if mode == "chat":
        hist.append({"role": "user", "content": text})
        hist.append({"role": "assistant", "content": reply})
        if len(hist) > 40:
            del hist[:-40]
    if hasattr(admin_db, "add_log"):
        try:
            admin_db.add_log(session_id, mode, text, reply)
        except Exception:
            pass
    return web.json_response({
        "status": "ok",
        "sessionid": session_id,
        "reply": reply,
        "tts_engine": used_engine,
        "audiotype": auto_audiotype,
        "sentences": len(sentences),
        "audio_url": audio_url,
        "has_ref_audio": bool(_resolve_avatar_ref_wav(avatar_id, voice)),
    })


async def interrupt_talk(request):
    params = await request.json()
    session = session_manager.get(params.get("sessionid"))
    if session and session.get("audio_track") and hasattr(session["audio_track"], "clear"):
        session["audio_track"].clear()
    return web.json_response({"status": "interrupted"})


async def humanaudio(request):
    session_id = ""
    avatar_id = ""
    use_ref = False
    defer_play = False
    audio_data = b""
    filename = ""

    ctype = (request.content_type or "").lower()
    if "application/json" in ctype:
        body = await request.json()
        session_id = str(body.get("sessionid") or "").strip()
        avatar_id = str(body.get("avatar_id") or "").strip()
        use_ref = bool(body.get("use_ref", True))
        defer_play = bool(body.get("defer_play", False))
    else:
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "sessionid":
                session_id = (await part.text()).strip()
            elif part.name == "avatar_id":
                avatar_id = (await part.text()).strip()
            elif part.name == "use_ref":
                use_ref = (await part.text()).strip().lower() in ("1", "true", "yes")
            elif part.name == "defer_play":
                defer_play = (await part.text()).strip().lower() in ("1", "true", "yes")
            elif part.name in ("file", "audio"):
                filename = part.filename or "upload.wav"
                audio_data = await part.read(decode=False)

    session = session_manager.get(session_id)
    if not session:
        return web.json_response({"error": "Chưa kết nối WebRTC"}, status=400)

    aid = avatar_id or session.get("avatar_id") or ""
    if use_ref and not audio_data:
        ref_path = _resolve_avatar_ref_wav(aid)
        if not ref_path or not os.path.isfile(ref_path):
            return web.json_response(
                {"error": f"Nhân vật '{aid}' chưa có âm thanh gốc (ref_voice.wav / ref.wav) trong video."},
                status=404,
            )
        with open(ref_path, "rb") as f:
            audio_data = f.read()
        filename = os.path.basename(ref_path)

    if not audio_data:
        return web.json_response({"error": "Thiếu tệp âm thanh."}, status=400)

    pcm = await _asyncio.to_thread(decode_bytes_to_pcm16, audio_data, 48000)
    if pcm.size == 0:
        return web.json_response(
            {"error": "Không giải mã được tệp âm thanh (hỗ trợ .wav, .mp3, .m4a, .ogg, .mp4)."},
            status=400,
        )

    audio_track = session.get("audio_track")
    if audio_track is not None and hasattr(audio_track, "put_pcm"):
        audio_track.clear()
        if defer_play:
            if len(pcm) > 0 and hasattr(audio_track, "start_clock_playback"):
                audio_track.start_clock_playback(pcm, offset_sec=0.0, playback_rate=1.0)
        else:
            audio_track.put_pcm(pcm)

    wav_out = pcm16_to_wav_bytes(pcm, sample_rate=48000)
    _PENDING_AUDIO[session_id] = {
        "bytes": wav_out,
        "content_type": "audio/wav",
        "pcm": pcm,
    }
    duration_sec = round(pcm.size / 48000.0, 2)
    audio_url = f"/api/session_audio/{session_id}?t={int(_time.time() * 1000)}"

    logger.info(f"[{session_id}] Sẵn sàng âm thanh trực tiếp ({filename}, {duration_sec}s, defer={defer_play}) cho avatar '{aid}'")
    return web.json_response({
        "status": "ok",
        "sessionid": session_id,
        "avatar_id": aid,
        "filename": filename,
        "bytes": len(audio_data),
        "duration_sec": duration_sec,
        "audio_url": audio_url,
    })


async def api_session_audio(request):
    sid = request.match_info.get("session_id", "").strip()
    item = _PENDING_AUDIO.get(sid)
    if not item:
        idle_wav = _get_silent_idle_wav()
        return _serve_audio_with_range(
            request,
            idle_wav,
            "audio/wav",
            extra_headers={"X-Audio-State": "idle", "X-TTS-Engine": "idle"},
        )
    if isinstance(item, dict):
        data = item["bytes"]
        content_type = item["content_type"]
        pcm_arr = item.get("pcm")
        eng = str(item.get("engine") or "")
        state_hdr = str(item.get("state") or "ready")
    else:
        data, content_type = item
        pcm_arr = None
        eng = ""
        state_hdr = "ready"
    safe_data, safe_ctype = _ensure_playable_audio(data, pcm_arr, content_type)
    return _serve_audio_with_range(
        request,
        safe_data,
        safe_ctype,
        extra_headers={"X-Audio-State": state_hdr, "X-TTS-Engine": eng},
    )


async def api_session_audio_sync(request):
    """Đồng bộ phát/tạm dừng/phát lại/hiệu chỉnh đồng hồ giữa thẻ <audio> trình duyệt và luồng nhép môi Wav2Lip."""
    sid = request.match_info.get("session_id", "").strip()
    session = session_manager.get(sid)
    if not session:
        return web.json_response({"error": "Không tìm thấy phiên."}, status=404)

    body = await request.json() if request.can_read_body else {}
    action = str(body.get("action") or "play").strip().lower()
    try:
        offset_sec = max(0.0, float(body.get("offset_sec") or 0.0))
    except (TypeError, ValueError):
        offset_sec = 0.0
    try:
        playback_rate = max(0.25, min(3.0, float(body.get("playback_rate") or 1.0)))
    except (TypeError, ValueError):
        playback_rate = 1.0

    audio_track = session.get("audio_track")
    if audio_track is None or not hasattr(audio_track, "put_pcm"):
        return web.json_response({"status": "ok", "synced": False})

    if action == "tick":
        if hasattr(audio_track, "sync_clock"):
            audio_track.sync_clock(offset_sec, playback_rate=playback_rate)
        return web.json_response({"status": "ok", "action": "tick", "synced": True})

    audio_track.clear()
    if action in ("pause", "stop", "ended"):
        if hasattr(audio_track, "stop_clock_playback"):
            audio_track.stop_clock_playback()
        return web.json_response({"status": "ok", "action": action, "synced": True})

    item = _PENDING_AUDIO.get(sid)
    pcm = item.get("pcm") if isinstance(item, dict) else None
    if pcm is not None and len(pcm) > 0:
        if hasattr(audio_track, "start_clock_playback"):
            audio_track.start_clock_playback(pcm, offset_sec=offset_sec, playback_rate=playback_rate)
        else:
            start_sample = int(offset_sec * 48000)
            if start_sample >= len(pcm):
                start_sample = 0
            audio_track.put_pcm(pcm[start_sample:])
        remaining = max(0.0, (len(pcm) / 48000.0) - offset_sec)
        return web.json_response({
            "status": "ok",
            "action": "play",
            "offset_sec": round(offset_sec, 3),
            "remaining_sec": round(remaining, 2),
            "playback_rate": playback_rate,
            "synced": True,
        })

    return web.json_response({"status": "ok", "synced": False})


async def api_detach_webrtc(request):
    """Đóng PeerConnection nền khi chuyển sang /video_feed nhưng GIỮ NGUYÊN phiên trong session_manager."""
    from server.rtc_manager import rtc_manager

    sid = request.match_info.get("session_id", "").strip()
    session = session_manager.get(sid)
    if not session:
        return web.json_response({"status": "ok", "detached": False})
    session["pc"] = None
    audio_track = session.get("audio_track")
    if audio_track is not None:
        audio_track._last_recv_ts = 0.0
    await rtc_manager.remove(sid, remove_session=False)
    logger.info(f"[{sid}] Đã tách kết nối WebRTC nền -> giữ phiên dùng /video_feed đồng bộ 1 luồng.")
    return web.json_response({"status": "ok", "detached": True, "session_alive": session_manager.get(sid) is not None})


async def record_video(request):
    params = await request.json() if request.can_read_body else {}
    sid = str(params.get("sessionid") or "").strip()
    action = str(params.get("type") or params.get("action") or "start").strip().lower()
    session = session_manager.get(sid) if sid else None
    vtrack = session.get("video_track") if session else None

    if action == "start":
        if vtrack is None or not hasattr(vtrack, "start_recording"):
            return web.json_response({"error": "Chưa có luồng video đang chạy để quay."}, status=400)
        os.makedirs("data/recordings", exist_ok=True)
        filename = f"live_{sid}_{int(_time.time())}.mp4"
        out_path = os.path.join("data", "recordings", filename)
        vtrack.start_recording(out_path)
        session["recording_path"] = out_path
        return web.json_response({
            "status": "ok",
            "action": "start",
            "filename": filename,
            "message": f"Đang quay video -> {filename}",
        })

    if action in ("stop", "end", "download"):
        rec_path = ""
        if vtrack is not None and hasattr(vtrack, "stop_recording"):
            rec_path = vtrack.stop_recording()
        if not rec_path and session:
            rec_path = session.get("recording_path", "")
        if not rec_path or not os.path.isfile(rec_path):
            return web.json_response({"error": "Chưa có bản ghi video. Hãy bấm 'Bắt đầu quay' trước."}, status=404)
        filename = os.path.basename(rec_path)
        return web.json_response({
            "status": "ok",
            "action": action,
            "filename": filename,
            "download_url": f"/api/record/{sid}?t={int(_time.time() * 1000)}",
            "message": f"Đã dừng quay và sẵn sàng tải: {filename}",
        })

    return web.json_response({"status": "ok", "action": action})


async def api_record_download(request):
    sid = request.match_info.get("session_id", "").strip()
    session = session_manager.get(sid)
    rec_path = session.get("recording_path", "") if session else ""
    if not rec_path or not os.path.isfile(rec_path):
        return web.json_response({"error": "Không tìm thấy tệp video đã quay."}, status=404)
    return web.FileResponse(
        rec_path,
        headers={
            "Content-Disposition": f'attachment; filename="{os.path.basename(rec_path)}"',
            "Cache-Control": "no-store",
        },
    )


async def set_audiotype(request):
    params = await request.json() if request.can_read_body else {}
    sid = str(params.get("sessionid") or "").strip()
    try:
        audiotype = int(params.get("audiotype", 1))
    except (TypeError, ValueError):
        audiotype = 1
    session = session_manager.get(sid) if sid else None
    if session is not None:
        session["audiotype"] = audiotype
        vtrack = session.get("video_track")
        if vtrack is not None and hasattr(vtrack, "avatar") and hasattr(vtrack.avatar, "set_audiotype"):
            vtrack.avatar.set_audiotype(audiotype)
    return web.json_response({"status": "ok", "sessionid": sid, "audiotype": audiotype})


async def rtmp_start(request):
    params = await request.json() if request.can_read_body else {}
    return web.json_response(rtmp_streamer.start(params.get("url", ""), params.get("sessionid", "")))


async def rtmp_stop(request):
    return web.json_response(rtmp_streamer.stop())


async def virtualcam_start(request):
    params = await request.json() if request.can_read_body else {}
    return web.json_response(virtualcam_streamer.start(params.get("device", "OBS Virtual Camera"), params.get("sessionid", "")))


async def virtualcam_stop(request):
    return web.json_response(virtualcam_streamer.stop())



import asyncio
import glob
import os
import cv2
import edge_tts

import asyncio as _asyncio
import cv2 as _cv2
import edge_tts as _edge_tts

async def video_feed(request):
    sid = (request.query.get("sessionid") or "").strip()
    avatar_id = (request.query.get("avatar_id") or "minhthu").strip()
    raw_model = (request.query.get("model") or "").strip().lower()
    if sid:
        session_manager.touch(sid)
    session = session_manager.get(sid) if sid else None
    vtrack = session.get("video_track") if session else None

    if vtrack is None:
        from streamout.webrtc import AvatarVideoTrack, AvatarAudioTrack
        from server.webrtc import _resolve_avatar_video, _resolve_avatar_model
        model = _resolve_avatar_model(avatar_id, raw_model)
        atrack = session.get("audio_track") if session else AvatarAudioTrack()
        vtrack = AvatarVideoTrack(_resolve_avatar_video(avatar_id), audio_track=atrack, avatar_id=avatar_id, model=model)
        if sid:
            session_manager.register(
                sid=sid,
                avatar_id=avatar_id,
                model=model,
                transport="mjpeg",
                video_track=vtrack,
                audio_track=atrack,
            )
    logger.info(
        f"[/video_feed] Gắn luồng khẩu hình sid={sid or 'anon'} avatar={avatar_id} "
        f"model={getattr(getattr(vtrack, 'avatar', None), 'model_name', raw_model or 'auto')}"
    )

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
        },
    )
    await resp.prepare(request)
    jpeg_quality = max(70, min(98, int((CONFIG.get("webrtc", {}) or {}).get("mjpeg_quality", 90) or 90)))
    target_fps = max(10, min(60, int((CONFIG.get("webrtc", {}) or {}).get("video_fps", 25) or 25)))
    frame_interval = 1.0 / float(target_fps)
    next_frame_at = _time.perf_counter()
    last_ts = next_frame_at
    first_frame = True
    try:
        while True:
            if not first_frame:
                now = _time.perf_counter()
                wait = next_frame_at - now
                if wait > 0:
                    await _asyncio.sleep(wait)
                elif wait < -(frame_interval * 2.0):
                    # Tránh dồn khung tua nhanh khi CPU trễ hơn 2 khung hình
                    next_frame_at = _time.perf_counter()
            else:
                first_frame = False
            next_frame_at += frame_interval

            t_frame = _time.perf_counter()
            try:
                dt = max(frame_interval * 0.5, min(0.16, t_frame - last_ts))
                last_ts = t_frame
                n_chunks = max(1, int(round(dt / 0.02)))
                try:
                    frame = await _asyncio.to_thread(vtrack.next_synced_frame, True, n_chunks)
                except Exception:
                    frame = vtrack.avatar.next_idle_frame()
                ok, buf = _cv2.imencode(".jpg", frame, [int(_cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                if ok:
                    jpg = buf.tobytes()
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    )
                    await resp.write(header + jpg + b"\r\n")
            except (_asyncio.CancelledError, ConnectionResetError):
                raise
            except Exception as frame_exc:
                logger.warning(f"[/video_feed] Bỏ qua lỗi 1 khung hình: {frame_exc}")
                await _asyncio.sleep(0.05)
                continue
    except (_asyncio.CancelledError, ConnectionResetError):
        pass
    finally:
        if sid:
            sess = session_manager.get(sid)
            if sess is not None and sess.get("pc") is None:
                if sid.startswith("verify_"):
                    session_manager.remove(sid)
                else:
                    sess["mjpeg_disconnected_at"] = _time.time()
    return resp


async def api_tts_play(request):
    text = ""
    voice = ""
    ref_text = ""
    voice_mode = "clone"
    lang = "auto"
    avatar_id = ""
    session_id = ""
    if request.method == "POST":
        try:
            body = await request.json()
            text = (body.get("text") or "").strip()
            voice = (body.get("voice") or "").strip()
            ref_text = (body.get("ref_text") or "").strip()
            voice_mode = str(body.get("voice_mode") or "clone").strip().lower()
            lang = (body.get("lang") or "auto").strip()
            avatar_id = (body.get("avatar_id") or "").strip()
            session_id = (body.get("sessionid") or body.get("session_id") or "").strip()
        except Exception:
            pass
    if not text:
        text = (request.query.get("text") or "").strip()
    if not voice:
        voice = (request.query.get("voice") or "").strip()
    if request.query.get("voice_mode"):
        voice_mode = str(request.query.get("voice_mode")).strip().lower()
    if lang == "auto":
        lang = (request.query.get("lang") or "auto").strip()
    if not avatar_id:
        avatar_id = (request.query.get("avatar_id") or "").strip()
    if not session_id:
        session_id = (request.query.get("sessionid") or request.query.get("session_id") or "").strip()

    if not text:
        return web.json_response({"error": "Thiếu nội dung text"}, status=400)

    try:
        audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
            text,
            avatar_id=avatar_id,
            voice=voice,
            lang=lang,
            ref_text=ref_text,
            voice_mode=voice_mode,
        )
        if not audio_bytes:
            return web.json_response(
                {"error": "TTS trả về dữ liệu âm thanh rỗng (0 byte)."}, status=502
            )
        if session_id and session_manager.get(session_id) is not None:
            pcm = await _asyncio.to_thread(decode_bytes_to_pcm16, audio_bytes, 48000)
            _PENDING_AUDIO[session_id] = {
                "bytes": audio_bytes,
                "content_type": content_type,
                "pcm": pcm,
                "engine": used_engine,
            }
        return web.Response(
            body=audio_bytes,
            content_type=content_type,
            headers={
                "Cache-Control": "no-store",
                "X-TTS-Engine": used_engine,
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Expose-Headers": "X-TTS-Engine, Content-Length",
            },
        )
    except VoiceCloningUnavailableError as vc_exc:
        return web.json_response(
            {"error": str(vc_exc), "code": "VOICE_CLONING_UNAVAILABLE", "voice_mode": voice_mode},
            status=503,
        )
    except Exception as exc:
        logger.warning(f"Lỗi /api/tts_play ({voice}): {exc}")
        return web.json_response(
            {"error": f"Lỗi tổng hợp giọng nói: {exc}"}, status=502
        )


async def api_script_start(request):
    """Bắt đầu kịch bản Livestream AI 24/7 cho phiên hiện tại và tổng hợp câu đầu tiên."""
    body = await request.json() if request.can_read_body else {}
    sid = str(body.get("sessionid") or "").strip()
    session = session_manager.get(sid)
    if not session:
        return web.json_response({"error": "Hãy bấm 'Bật Live' trước khi chạy kịch bản 24/7."}, status=400)

    raw_lines = body.get("lines") or []
    if isinstance(raw_lines, str):
        raw_lines = raw_lines.splitlines()
    lines = [str(x).strip() for x in raw_lines if str(x).strip()]
    if not lines:
        return web.json_response({"error": "Vui lòng nhập ít nhất 1 dòng kịch bản bán hàng."}, status=400)

    interval_sec = max(0.5, min(30.0, float(body.get("interval_sec") or 2.0)))
    loop = bool(body.get("loop", True))
    avatar_id = (body.get("avatar_id") or session.get("avatar_id") or "").strip()
    voice = (body.get("voice") or session.get("voice") or "").strip()

    state = {
        "sessionid": sid,
        "avatar_id": avatar_id,
        "voice": voice,
        "lines": lines,
        "interval_sec": interval_sec,
        "loop": loop,
        "index": 0,
        "running": True,
    }
    _LIVESTREAM_SCRIPTS[sid] = state
    return await _synthesize_script_line(state, 0)


async def _synthesize_script_line(state: dict, idx: int) -> web.Response:
    sid = state["sessionid"]
    lines = state["lines"]
    raw_text = lines[idx]
    cfg = get_livestream_config()
    prod = get_pinned_product() or {}
    ctx = {
        "shop_name": cfg.get("shop_name") or "Shop",
        "product_name": prod.get("name") or "sản phẩm trên live",
        "price": prod.get("price") or "giá ưu đãi",
        "voucher": cfg.get("voucher_value") or "ưu đãi hôm nay",
    }
    try:
        text = raw_text.format(**ctx)
    except Exception:
        text = raw_text
    audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
        text,
        avatar_id=state["avatar_id"],
        voice=state["voice"],
    )
    pcm = decode_bytes_to_pcm16(audio_bytes, target_rate=48000) if audio_bytes else await edge_fallback_engine.synthesize_pcm(text)
    audio_url = ""
    if audio_bytes:
        _PENDING_AUDIO[sid] = {
            "bytes": audio_bytes,
            "content_type": content_type,
            "pcm": pcm,
        }
        audio_url = f"/api/session_audio/{sid}?t={int(_time.time() * 1000)}"
    state["index"] = idx
    return web.json_response({
        "status": "ok",
        "running": state["running"],
        "index": idx,
        "total": len(lines),
        "text": text,
        "tts_engine": used_engine,
        "audio_url": audio_url,
        "interval_sec": state["interval_sec"],
    })


async def api_script_next(request):
    """Chuyển sang câu tiếp theo trong kịch bản Livestream 24/7 (tự lặp lại từ đầu nếu loop=True)."""
    body = await request.json() if request.can_read_body else {}
    sid = str(body.get("sessionid") or "").strip()
    state = _LIVESTREAM_SCRIPTS.get(sid)
    if not state or not state.get("running"):
        return web.json_response({"status": "stopped", "running": False})
    if not session_manager.get(sid):
        state["running"] = False
        return web.json_response({"status": "stopped", "running": False, "error": "Phiên đã kết thúc."})

    nxt = state["index"] + 1
    if nxt >= len(state["lines"]):
        if not state.get("loop", True):
            state["running"] = False
            return web.json_response({"status": "completed", "running": False})
        nxt = 0
    return await _synthesize_script_line(state, nxt)


async def api_script_stop(request):
    body = await request.json() if request.can_read_body else {}
    sid = str(body.get("sessionid") or "").strip()
    state = _LIVESTREAM_SCRIPTS.get(sid)
    if state:
        state["running"] = False
    session = session_manager.get(sid)
    if session and session.get("audio_track"):
        session["audio_track"].clear()
    return web.json_response({"status": "stopped", "running": False})


async def api_script_status(request):
    sid = (request.query.get("sessionid") or "").strip()
    state = _LIVESTREAM_SCRIPTS.get(sid)
    if not state:
        return web.json_response({"running": False, "index": 0, "total": 0})
    return web.json_response({
        "running": bool(state.get("running")),
        "index": state.get("index", 0),
        "total": len(state.get("lines") or []),
        "interval_sec": state.get("interval_sec", 2.0),
    })


async def api_livestream_get_config(request):
    return web.json_response({
        "config": get_livestream_config(),
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_save_config(request):
    body = await request.json() if request.can_read_body else {}
    if not isinstance(body, dict):
        return web.json_response({"error": "Dữ liệu cấu hình không hợp lệ."}, status=400)
    saved = save_livestream_config(body)
    return web.json_response({"status": "ok", "config": saved})


async def api_livestream_list_products(request):
    return web.json_response({
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_add_product(request):
    body = await request.json() if request.can_read_body else {}
    try:
        prod = add_product(
            name=body.get("name", ""),
            price=body.get("price", ""),
            original_price=body.get("original_price", ""),
            badge=body.get("badge", "Mall"),
            description=body.get("description", ""),
            pinned=bool(body.get("pinned", False)),
        )
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    return web.json_response({
        "status": "ok",
        "product": prod,
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_pin_product(request):
    try:
        pid = int(request.match_info.get("product_id", "0"))
    except ValueError:
        return web.json_response({"error": "ID sản phẩm không hợp lệ."}, status=400)
    prod = pin_product(pid)
    if not prod:
        return web.json_response({"error": "Không tìm thấy sản phẩm."}, status=404)
    return web.json_response({
        "status": "ok",
        "pinned_product": prod,
        "products": list_products(),
    })


async def api_livestream_delete_product(request):
    try:
        pid = int(request.match_info.get("product_id", "0"))
    except ValueError:
        return web.json_response({"error": "ID sản phẩm không hợp lệ."}, status=400)
    ok = delete_product(pid)
    if not ok:
        return web.json_response({"error": "Không tìm thấy sản phẩm."}, status=404)
    return web.json_response({
        "status": "ok",
        "products": list_products(),
        "pinned_product": get_pinned_product(),
    })


async def api_livestream_comment(request):
    """Nhận bình luận khách hàng (từ giao diện hoặc webhook Shopee/TikTok) và tự động trả lời khớp khẩu hình."""
    body = await request.json() if request.can_read_body else {}
    comment = str(body.get("comment") or body.get("text") or "").strip()
    username = str(body.get("username") or "Khách Live").strip() or "Khách Live"
    sid = str(body.get("sessionid") or "").strip()
    defer_play = bool(body.get("defer_play", True))

    if not comment:
        return web.json_response({"error": "Thiếu nội dung bình luận."}, status=400)

    cfg = get_livestream_config()
    auto_reply = bool(body.get("auto_reply", cfg.get("auto_reply_enabled", True)))
    pinned = get_pinned_product()

    reply_text = ""
    reply_source = "disabled"
    used_engine = ""
    audio_url = ""

    if auto_reply:
        reply_text, reply_source = await generate_sales_reply(
            comment, username=username, llm_client=llm_client
        )

    session = session_manager.get(sid) if sid else None
    if auto_reply and reply_text and session is not None:
        avatar_id = (body.get("avatar_id") or session.get("avatar_id") or "").strip()
        voice = (body.get("voice") or session.get("voice") or "").strip()
        audio_bytes, content_type, used_engine = await _synthesize_for_avatar(
            reply_text,
            avatar_id=avatar_id,
            voice=voice,
        )
        pcm = decode_bytes_to_pcm16(audio_bytes, target_rate=48000) if audio_bytes else await edge_fallback_engine.synthesize_pcm(reply_text)
        audio_track = session.get("audio_track")
        if audio_track is not None and hasattr(audio_track, "put_pcm") and len(pcm):
            audio_track.clear()
            if hasattr(audio_track, "start_clock_playback"):
                audio_track.start_clock_playback(pcm, offset_sec=0.0, playback_rate=1.0)
            elif not defer_play:
                audio_track.put_pcm(pcm)
        if audio_bytes:
            _PENDING_AUDIO[sid] = {
                "bytes": audio_bytes,
                "content_type": content_type,
                "pcm": pcm,
            }
            audio_url = f"/api/session_audio/{sid}?t={int(_time.time() * 1000)}"

    if hasattr(admin_db, "add_log"):
        try:
            admin_db.add_log(sid or "live_comment", "comment", f"{username}: {comment}", reply_text)
        except Exception:
            pass

    return web.json_response({
        "status": "ok",
        "username": username,
        "comment": comment,
        "reply": reply_text,
        "reply_source": reply_source,
        "tts_engine": used_engine,
        "audio_url": audio_url,
        "pinned_product": pinned,
    })


async def api_muxed_chunk_status(request):
    """Kiểm tra trạng thái dựng bất đồng bộ của chunk .mp4 (trả JSON ngay < 2ms)."""
    import re as _re

    chunk_id = request.match_info.get("chunk_id", "").strip().lower()
    if not _re.fullmatch(r"[a-f0-9]{8,40}", chunk_id):
        return web.json_response({"error": "chunk_id không hợp lệ."}, status=400)
    return web.json_response(
        get_chunk_status(chunk_id),
        headers={"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"},
    )


async def api_muxed_chunk(request):
    """Phục vụ tệp video .mp4 (H.264 + AAC) đã ghép cứng đồng bộ tuyệt đối cho từng câu."""
    import re as _re

    chunk_id = request.match_info.get("chunk_id", "").strip().lower()
    if not _re.fullmatch(r"[a-f0-9]{8,40}", chunk_id):
        return web.json_response({"error": "chunk_id không hợp lệ."}, status=400)
    mp4_path = await wait_for_chunk(chunk_id, timeout=240.0)
    if not mp4_path or not os.path.isfile(mp4_path):
        return web.json_response({"error": "Đoạn video chưa sẵn sàng hoặc đã hết hạn."}, status=404)
    return web.FileResponse(
        mp4_path,
        headers={
            "Content-Type": "video/mp4",
            "Cache-Control": "no-store",
            "Access-Control-Allow-Origin": "*",
        },
    )


async def api_upload_ref_voice(request: web.Request) -> web.Response:
    """Tải lên file giọng mẫu tùy chọn -> chuẩn hóa 24kHz mono PCM WAV để dùng cho Voice Cloning."""
    import re as _re
    import shutil as _shutil
    import subprocess as _sp

    reader = await request.multipart()
    raw_bytes = b""
    orig_name = "custom_ref.wav"
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name in ("file", "audio"):
            orig_name = part.filename or orig_name
            raw_bytes = await part.read(decode=False)

    if not raw_bytes:
        return web.json_response({"error": "Thiếu tệp âm thanh."}, status=400)

    out_dir = os.path.join("data", "custom_voices")
    os.makedirs(out_dir, exist_ok=True)
    stem = _re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(orig_name))[0]).strip("_") or "voice"
    out_wav = os.path.join(out_dir, f"{stem}_{int(_time.time())}.wav")
    tmp_in = out_wav + ".in"
    with open(tmp_in, "wb") as f:
        f.write(raw_bytes)
    try:
        ffmpeg_bin = _shutil.which("ffmpeg")
        ok = False
        if ffmpeg_bin:
            proc = _sp.run(
                [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", tmp_in, "-t", "12", "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", out_wav],
                capture_output=True, text=True, timeout=30,
            )
            ok = proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 1024
        if not ok:
            pcm = decode_bytes_to_pcm16(raw_bytes, target_rate=24000)
            if pcm.size == 0:
                return web.json_response({"error": "Không giải mã được tệp giọng mẫu."}, status=400)
            with open(out_wav, "wb") as f:
                f.write(pcm16_to_wav_bytes(pcm, sample_rate=24000))
        valid, info = _validate_wav_file(out_wav)
        if not valid:
            return web.json_response({"error": f"File giọng mẫu không hợp lệ: {info}"}, status=400)
        return web.json_response({
            "status": "ok",
            "ref_file": out_wav.replace("\\", "/"),
            "info": info,
        })
    finally:
        if os.path.isfile(tmp_in):
            try:
                os.remove(tmp_in)
            except OSError:
                pass


def setup_routes(app: web.Application):
    register_avatar_preview_routes(app)
    app.router.add_get("/", index)
    app.router.add_get("/video_feed", video_feed)
    app.router.add_get("/audio_feed", audio_feed)
    app.router.add_options("/audio_feed", audio_feed)
    app.router.add_post("/api/upload_ref_voice", api_upload_ref_voice)
    app.router.add_get("/api/muxed_chunk/{chunk_id}/status", api_muxed_chunk_status)
    app.router.add_get("/api/muxed_chunk/{chunk_id}", api_muxed_chunk)
    app.router.add_get("/api/tts_play", api_tts_play)
    app.router.add_post("/api/tts_play", api_tts_play)
    app.router.add_get("/api/session_audio/{session_id}", api_session_audio)
    app.router.add_post("/api/session_audio/{session_id}/sync", api_session_audio_sync)
    app.router.add_post("/api/session/{session_id}/detach_webrtc", api_detach_webrtc)
    app.router.add_post("/api/livestream/script/start", api_script_start)
    app.router.add_post("/api/livestream/script/next", api_script_next)
    app.router.add_post("/api/livestream/script/stop", api_script_stop)
    app.router.add_get("/api/livestream/script/status", api_script_status)
    app.router.add_get("/api/livestream/config", api_livestream_get_config)
    app.router.add_post("/api/livestream/config", api_livestream_save_config)
    app.router.add_get("/api/livestream/products", api_livestream_list_products)
    app.router.add_post("/api/livestream/products", api_livestream_add_product)
    app.router.add_post("/api/livestream/products/{product_id}/pin", api_livestream_pin_product)
    app.router.add_delete("/api/livestream/products/{product_id}", api_livestream_delete_product)
    app.router.add_post("/api/livestream/comment", api_livestream_comment)
    app.router.add_get('/index-en.html', lambda req: web.FileResponse('web/index-en.html'))
    app.router.add_get('/en', lambda req: web.FileResponse('web/index-en.html'))
    app.router.add_get("/dashboard", dashboard_page)
    app.router.add_get("/avatars", avatars_page)
    app.router.add_get("/admin", admin_page)
    app.router.add_get("/tts/index.html", tts_page)
    app.router.add_get("/virtualcam.html", virtualcam_page)
    app.router.add_post("/offer", offer)
    app.router.add_post("/human", human)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/record", record_video)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/api/rtmp/start", rtmp_start_fixed)
    app.router.add_post("/api/rtmp/stop", rtmp_stop)
    app.router.add_post("/api/virtualcam/start", virtualcam_start_fixed)
    app.router.add_post("/api/virtualcam/stop", virtualcam_stop)
    setup_avatar_routes(app)
    setup_asr_routes(app)
    _register_extra_routes(app)
    app.router.add_static("/web/", path="web", name="web")


# === [AUTO-ENABLED FEATURES] ===
import json as _json
from pathlib import Path as _Path
from server.task_manager import task_manager as _task_manager


def _load_avatar_voices_map():
    vp = _Path("data/avatar_voices.json")
    if vp.is_file():
        try:
            return _json.loads(vp.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


async def api_sessions_list(request):
    session_manager.prune_stale()
    items = []
    for s in session_manager.list_sessions():
        items.append({
            "sid": s.get("sid"),
            "sessionid": s.get("sessionid"),
            "avatar_id": s.get("avatar_id"),
            "model": s.get("model"),
            "voice": s.get("voice"),
            "transport": s.get("transport"),
            "muted": s.get("muted", False),
            "started_at": s.get("started_at"),
            "last_seen": s.get("last_seen"),
            "pc_state": getattr(s.get("pc"), "connectionState", "none") if s.get("pc") is not None else "none",
        })
    return web.json_response({"sessions": items, "count": len(items)})


async def api_sessions_cleanup(request: web.Request) -> web.Response:
    body = {}
    if request.can_read_body:
        try:
            body = await request.json()
        except Exception:
            body = {}
    all_inactive = bool((body or {}).get("all_inactive", True))
    removed = session_manager.prune_stale(max_idle_sec=30.0, all_inactive=all_inactive)
    return web.json_response({
        "status": "ok",
        "removed": removed,
        "removed_count": len(removed),
        "remaining": len(session_manager.list_sessions()),
    })


async def api_global_config(request: web.Request) -> web.Response:
    """Single Source of Truth cho Bảng điều khiển / Phòng điều khiển."""
    from avatars import get_available_models
    from config import get_audio_lip_offset_frames, get_gesture_speed
    from server.model_weights import get_cpu_model_info as _get_cpu_model_info
    from tts.local_vixtts import get_status as _vixtts_status

    avatar_cfg = CONFIG.get("avatar", {}) or {}
    tts_cfg = CONFIG.get("tts", {}) or {}
    server_cfg = CONFIG.get("server", {}) or {}
    webrtc_cfg = CONFIG.get("webrtc", {}) or {}
    stream_cfg = CONFIG.get("stream", {}) or {}
    default_id = str(avatar_cfg.get("default_id") or avatar_cfg.get("name") or "minhthu").strip()
    raw_engine = str(tts_cfg.get("engine") or "xtts").strip().lower()
    display_tts = "vixtts (in-process)" if raw_engine in ("xtts", "vixtts") else raw_engine
    vx = _vixtts_status()
    cpu_models = await asyncio.to_thread(_get_cpu_model_info, default_id)
    active_model = str(avatar_cfg.get("model") or "wav2lip").strip().lower()
    if active_model not in cpu_models:
        active_model = "wav2lip"
    active_info = cpu_models.get(active_model) or {}
    return web.json_response({
        "avatar_model": active_model,
        "active_weight": str(active_info.get("file_name") or ""),
        "active_sha256": str(active_info.get("sha256") or ""),
        "default_avatar_id": default_id,
        "available_models": cpu_models,
        "tts_engine": display_tts,
        "tts_engine_raw": raw_engine,
        "ref_voice": str(tts_cfg.get("ref_file") or tts_cfg.get("voice") or "").replace("\\", "/"),
        "transport": str(server_cfg.get("transport") or "webrtc"),
        "port": int(server_cfg.get("port") or 8030),
        "batch_size": int(avatar_cfg.get("batch_size") or 2),
        "fps": int(webrtc_cfg.get("video_fps") or avatar_cfg.get("fps") or 25),
        "push_url": str(stream_cfg.get("push_url") or ""),
        "audio_lip_offset_frames": get_audio_lip_offset_frames(),
        "gesture_speed": get_gesture_speed(),
        "vixtts_ready": bool(vx.get("ready")),
    })


async def api_tasks_list(request):
    tasks = _task_manager.get_all()
    return web.json_response({"tasks": tasks, "count": len(tasks)})


async def api_virtualcam_status(request):
    return web.json_response(virtualcam_streamer.get_status())


async def api_rtmp_status(request):
    return web.json_response(rtmp_streamer.get_status())


async def api_avatar_voices(request):
    return web.json_response({"voices": _load_avatar_voices_map()})


async def api_asr_transcribe(request):
    data = await request.json() if request.can_read_body else {}
    text = (data.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "Thiếu nội dung text"}, status=400)
    return web.json_response({"status": "ok", "text": text})


async def rtmp_start_fixed(request):
    params = await request.json() if request.can_read_body else {}
    url = (params.get("url") or params.get("rtmp_url") or "").strip()
    if url:
        rtmp_streamer.rtmp_url = url
    try:
        return web.json_response(rtmp_streamer.start())
    except Exception as exc:
        return web.json_response({"running": False, "error": str(exc)}, status=400)


async def virtualcam_start_fixed(request):
    params = await request.json() if request.can_read_body else {}
    if params.get("device"):
        virtualcam_streamer.device = params["device"]
    if params.get("backend"):
        virtualcam_streamer.backend = params["backend"]
    if params.get("width"):
        virtualcam_streamer.width = int(params["width"])
    if params.get("height"):
        virtualcam_streamer.height = int(params["height"])
    if params.get("fps"):
        virtualcam_streamer.fps = int(params["fps"])
    if "mirror" in params:
        virtualcam_streamer.mirror = bool(params["mirror"])
    try:
        return web.json_response(virtualcam_streamer.start())
    except Exception as exc:
        return web.json_response({"running": False, "error": str(exc)}, status=400)


async def api_sync_offset(request):
    """Đọc hoặc cập nhật nhanh offset_ms (căn chỉnh độ trễ khẩu hình) trực tiếp không cần khởi động lại server."""
    from config import get_model_offset_ms, set_model_offset_ms

    if request.method == "POST":
        body = await request.json() if request.can_read_body else {}
        if "audio_video_offset_ms" in body:
            set_model_offset_ms("global", float(body["audio_video_offset_ms"]))
        if "model" in body and "offset_ms" in body:
            set_model_offset_ms(str(body["model"]), float(body["offset_ms"]))
        if isinstance(body.get("model_offsets_ms"), dict):
            for mdl, val in body["model_offsets_ms"].items():
                set_model_offset_ms(str(mdl), float(val))

    return web.json_response({
        "status": "ok",
        "webrtc_offset_ms": float(CONFIG.get("webrtc", {}).get("audio_video_offset_ms", 0.0) or 0.0),
        "effective_offsets_ms": {
            "ultralight": get_model_offset_ms("ultralight"),
            "musetalk": get_model_offset_ms("musetalk"),
            "wav2lip": get_model_offset_ms("wav2lip"),
        },
    })


async def api_tts_defaults(request):
    """Trả về cấu hình Auto-mapping trung thực theo từng Avatar ID (chỉ chọn ultralight nếu thực sự có checkpoint)."""
    from avatars import _has_ultralight_weights, get_available_models
    from server.webrtc import _resolve_avatar_model

    avatar_cfg = CONFIG.get("avatar", {}) or {}
    tts_cfg = CONFIG.get("tts", {}) or {}
    aid = (request.query.get("avatar_id") or avatar_cfg.get("default_id") or "minhthu").strip()
    ref_wav = _resolve_avatar_ref_wav(aid)
    ref_txt = _resolve_avatar_ref_text(aid, ref_wav=ref_wav)
    avail = get_available_models(aid)
    has_ul_weights = _has_ultralight_weights(aid)
    resolved_model = _resolve_avatar_model(aid, None)
    if resolved_model == "ultralight" and not has_ul_weights:
        resolved_model = "wav2lip"
    elif resolved_model == "musetalk" and not (avail.get("musetalk") or {}).get("available"):
        resolved_model = "wav2lip"
    effective_model = resolved_model
    return web.json_response({
        "avatar_id": aid,
        "model": resolved_model,
        "effective_model": effective_model,
        "has_ultralight_weights": has_ul_weights,
        "available_models": avail,
        "voice_mode": "clone",
        "strict_voice_clone": bool(tts_cfg.get("strict_voice_clone", True)),
        "tts_engine": str(tts_cfg.get("engine") or "xtts").strip().lower(),
        "tts_mode": "in_process",
        "tts_endpoint": "/api/tts/clone",
        "ref_file": ref_wav.replace("\\", "/") if ref_wav else str(tts_cfg.get("voice") or "vi-VN-HoaiMyNeural"),
        "ref_text": ref_txt,
        "sovits_url": os.getenv("SOVITS_URL") or str(tts_cfg.get("sovits_url") or ""),
    })


async def api_tts_status(request: web.Request) -> web.Response:
    from tts.local_vixtts import get_status

    return web.json_response(get_status(), headers={"Access-Control-Allow-Origin": "*"})


async def api_tts_voices(request: web.Request) -> web.Response:
    """Trả về toàn bộ danh sách giọng ngay trên cổng 8030 (giọng thật avatar + giọng upload + EdgeTTS)."""
    voices: list[dict] = []
    avatars_root = os.path.join("data", "avatars")
    if os.path.isdir(avatars_root):
        for name in sorted(os.listdir(avatars_root)):
            p = _resolve_avatar_ref_wav(name)
            if p and os.path.isfile(p):
                voices.append({
                    "id": p.replace("\\", "/"),
                    "name": f"{name} (Giọng thật)",
                    "avatar_id": name,
                    "type": "clone",
                    "ref_file": p.replace("\\", "/"),
                })

    uploads_root = os.path.join("data", "uploads", "ref_voices")
    if os.path.isdir(uploads_root):
        for fname in sorted(os.listdir(uploads_root)):
            if fname.lower().endswith(".wav"):
                full = os.path.join(uploads_root, fname).replace("\\", "/")
                stem = os.path.splitext(fname)[0]
                voices.append({
                    "id": full,
                    "name": f"{stem} (Đã tải lên)",
                    "type": "clone_upload",
                    "ref_file": full,
                })

    for preset in ("vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural", "en-US-JennyNeural", "zh-CN-XiaoxiaoNeural"):
        voices.append({"id": preset, "name": preset, "type": "edgetts"})

    return web.json_response({"voices": voices, "total": len(voices)}, headers={"Access-Control-Allow-Origin": "*"})


async def api_tts_clone_unified(request: web.Request) -> web.Response:
    """
    Endpoint hợp nhất /api/tts/clone ngay trên cổng 8030:
      - JSON: {text, speaker_wav|avatar_id, language} -> audio/wav (in-process viXTTS).
      - Multipart: upload mẫu giọng (audioSample|audio_sample|file, voiceName|name, refText|ref_text) -> lưu WAV 24kHz.
    """
    import re as _re
    import shutil as _shutil
    import subprocess as _sp

    ctype = (request.content_type or "").lower()
    if "multipart/" in ctype:
        reader = await request.multipart()
        voice_name = ""
        ref_text = ""
        file_bytes = b""
        orig_ext = ".wav"
        while True:
            part = await reader.next()
            if part is None:
                break
            pname = part.name or ""
            if pname in ("voiceName", "name", "voice_name"):
                voice_name = (await part.text()).strip()
            elif pname in ("refText", "ref_text"):
                ref_text = (await part.text()).strip()
            elif pname in ("audioSample", "audio_sample", "file", "speaker_wav"):
                fname = part.filename or "sample.wav"
                orig_ext = os.path.splitext(fname)[1] or ".wav"
                file_bytes = await part.read(decode=False)

        if not file_bytes:
            return web.json_response({"error": "Thiếu tệp âm thanh mẫu."}, status=400)
        safe_name = _re.sub(r"[^a-zA-Z0-9_-]+", "_", voice_name or "custom_voice").strip("_") or "custom_voice"
        out_dir = os.path.join("data", "uploads", "ref_voices")
        os.makedirs(out_dir, exist_ok=True)
        tmp_in = os.path.join(out_dir, f".tmp_{safe_name}{orig_ext}")
        out_wav = os.path.join(out_dir, f"{safe_name}.wav")
        try:
            with open(tmp_in, "wb") as f:
                f.write(file_bytes)
            ff = _shutil.which("ffmpeg")
            if ff:
                _sp.run(
                    [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", tmp_in, "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", out_wav],
                    check=True,
                )
            else:
                _shutil.copy2(tmp_in, out_wav)
            if ref_text:
                with open(os.path.join(out_dir, f"{safe_name}.txt"), "w", encoding="utf-8") as f:
                    f.write(ref_text)
            ok, info = _validate_wav_file(out_wav)
            return web.json_response({
                "ok": ok,
                "name": safe_name,
                "ref_file": out_wav.replace("\\", "/"),
                "info": info,
            })
        finally:
            if os.path.isfile(tmp_in):
                try:
                    os.remove(tmp_in)
                except OSError:
                    pass

    body = await request.json()
    text = str(body.get("text") or "").strip()
    avatar_id = str(body.get("avatar_id") or "").strip()
    speaker_wav = str(body.get("speaker_wav") or body.get("voice") or "").strip()
    lang = str(body.get("language") or "vi").strip()
    if not text:
        return web.json_response({"error": "Thiếu nội dung text."}, status=400)
    resolved_wav = _resolve_avatar_ref_wav(avatar_id, speaker_wav if speaker_wav.lower().endswith(".wav") else "")
    try:
        from tts.local_vixtts import synthesize_wav_bytes

        wav_bytes = await _asyncio.to_thread(synthesize_wav_bytes, text, resolved_wav, lang)
        return web.Response(body=wav_bytes, content_type="audio/wav", headers={"Access-Control-Allow-Origin": "*"})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def api_tts_synthesize_unified(request: web.Request) -> web.Response:
    """Tổng hợp giọng nói trực tiếp trên cổng 8030 cho trang Quản lý giọng nói TTS."""
    body = await request.json()
    text = str(body.get("text") or body.get("input") or "").strip()
    voice = str(body.get("voice") or "").strip()
    lang = str(body.get("language") or "auto").strip()
    if not text:
        return web.json_response({"error": "Thiếu nội dung text."}, status=400)

    is_clone = voice.lower().endswith(".wav") or bool(_resolve_avatar_ref_wav(voice))
    mode = "clone" if is_clone else "custom"
    avatar_id = voice if os.path.isdir(os.path.join("data", "avatars", voice)) else ""
    try:
        audio_bytes, ctype, engine_used = await _synthesize_for_avatar(
            text,
            avatar_id=avatar_id,
            voice=voice,
            lang=lang,
            voice_mode=mode,
        )
        return web.Response(
            body=audio_bytes,
            content_type=ctype,
            headers={
                "Access-Control-Allow-Origin": "*",
                "X-TTS-Engine": engine_used,
            },
        )
    except VoiceCloningUnavailableError as exc:
        return web.json_response({"error": str(exc), "code": "VOICE_CLONING_UNAVAILABLE"}, status=503)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


def _build_idle_closed_mp4_sync(avatar_id: str) -> str:
    """Tạo (1 lần, cache lại) video vòng lặp nghỉ ngậm miệng idle_closed.mp4 25fps CFR cho avatar."""
    import shutil as _shutil
    import subprocess as _sp
    import numpy as _np
    from avatars.wav2lip_avatar import Wav2LipAvatar
    from server.muxed_renderer import _resize_frame_keep_hd

    aid = (avatar_id or "minhthu").strip()
    out_mp4 = os.path.join("data", "avatars", aid, "idle_closed.mp4")
    if os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 4096:
        return out_mp4

    ffmpeg_bin = _shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Thiếu FFmpeg để dựng idle_closed.mp4")

    # Ưu tiên silence_frames/ đã tạo sẵn bởi avatars/wav2lip/inference_silence.py nếu có
    frames = []
    silence_dir = os.path.join("data", "avatars", aid, "silence_frames")
    if os.path.isdir(silence_dir):
        import cv2 as _cv2
        s_paths = sorted(
            os.path.join(silence_dir, fn)
            for fn in os.listdir(silence_dir)
            if fn.lower().endswith((".png", ".jpg", ".jpeg"))
        )[:24]
        for sp in s_paths:
            img = _cv2.imread(sp)
            if img is not None:
                frames.append(img)

    if not frames:
        av = Wav2LipAvatar(avatar_id=aid, fps=25)
        av._select_natural_closed_idle_frames(count=24)
        src_idxs = list(av._idle_closed_indices[:24]) or [0]
        av.index = src_idxs[0]
        av._frame_pos = float(src_idxs[0])
        av.direction = 1
        silence = _np.zeros(int(round(len(src_idxs) * 48000.0 / 25.0)), dtype=_np.int16)
        frames, _ = av.render_muxed_frames(silence, n_frames=len(src_idxs), fps=25, offset_frames=0, batch_size=4)
        if not frames:
            frames = [av.frames[i].copy() for i in src_idxs]

    # Nối ping-pong mượt để không giật khi lặp vô hạn
    loop_frames = list(frames) + list(reversed(frames[1:-1])) if len(frames) > 2 else list(frames)
    first_scaled, out_w, out_h = _resize_frame_keep_hd(loop_frames[0], 960)
    tmp_mp4 = out_mp4 + ".tmp.mp4"
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", "25", "-i", "pipe:0",
        "-r", "25", "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", tmp_mp4,
    ]
    proc = _sp.Popen(cmd, stdin=_sp.PIPE, stdout=_sp.DEVNULL, stderr=_sp.PIPE)
    try:
        assert proc.stdin is not None
        for fr in loop_frames:
            sc, _, _ = _resize_frame_keep_hd(fr, 960)
            proc.stdin.write(sc.tobytes())
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait(timeout=120)
    if rc != 0 or not os.path.isfile(tmp_mp4) or os.path.getsize(tmp_mp4) <= 4096:
        raise RuntimeError(f"FFmpeg idle_closed.mp4 lỗi (rc={rc}): {err}")
    os.replace(tmp_mp4, out_mp4)
    return out_mp4


async def api_idle_video(request: web.Request) -> web.Response:
    import re as _re

    aid = request.match_info.get("avatar_id", "").strip()
    if not _re.fullmatch(r"[A-Za-z0-9_-]{1,64}", aid):
        return web.json_response({"error": "avatar_id không hợp lệ."}, status=400)
    if not os.path.isdir(os.path.join("data", "avatars", aid)):
        return web.json_response({"error": "Không tìm thấy avatar."}, status=404)
    try:
        mp4_path = await _asyncio.to_thread(_build_idle_closed_mp4_sync, aid)
        return web.FileResponse(
            mp4_path,
            headers={
                "Content-Type": "video/mp4",
                "Cache-Control": "no-store",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except Exception as exc:
        logger.warning(f"[IdleVideo] Lỗi dựng idle_closed.mp4 cho '{aid}': {exc}")
        return web.json_response({"error": str(exc)}, status=500)


async def api_cache_clear(request: web.Request) -> web.Response:
    """Xóa sạch cache muxed .mp4 và tùy chọn xóa RAM TTS cache."""
    removed_muxed = clear_muxed_cache()
    removed_tts_ram = len(_TTS_CACHE)
    _TTS_CACHE.clear()
    logger.info(f"[CacheClear] removed_muxed={removed_muxed} removed_tts_ram={removed_tts_ram}")
    return web.json_response({
        "status": "ok",
        "removed_muxed": removed_muxed,
        "removed_tts_ram": removed_tts_ram,
    })


async def api_health(request):
    """Endpoint giám sát sức khỏe cho Watchdog 24/7."""
    from tts.local_vixtts import get_status as _vixtts_status

    return web.json_response({
        "status": "ok",
        "uptime_sec": round(_time.time() - _SERVER_STARTED_AT, 1),
        "active_sessions": len(session_manager.list_sessions()),
        "tts_cache_items": len(_TTS_CACHE),
        "pending_audio": len(_PENDING_AUDIO),
        "vixtts": _vixtts_status(),
    })


async def api_models_status(request: web.Request) -> web.Response:
    """GET /api/models/status: trạng thái thật các trọng số chạy CPU (strict=True, có cache)."""
    from server.model_weights import get_models_status

    avatar_id = (request.query.get("avatar_id") or "").strip() or None
    data = await asyncio.to_thread(get_models_status, avatar_id)
    return web.json_response(data)


async def api_models_upload(request: web.Request) -> web.Response:
    """
    POST /api/models/upload: tải lên .pth/.pt/.onnx dạng stream theo chunk 1MB ra file .tmp,
    kiểm tra nạp thử strict=True trên CPU; lỗi phải xóa .tmp và giữ nguyên bản cũ.
    """
    from server.model_weights import (
        commit_uploaded_weight_sync,
        resolve_upload_dest,
        sanitize_filename,
    )

    if "multipart/" not in (request.content_type or "").lower():
        return web.json_response({"status": "error", "error": "Cần gửi multipart/form-data kèm file trọng số."}, status=400)

    target = ""
    avatar_id = ""
    orig_filename = ""
    tmp_path: _Path | None = None
    staged_tmp: _Path | None = None
    dest_path: _Path | None = None
    resolved_target = ""

    try:
        reader = await request.multipart()
        file_received = False
        total_bytes = 0
        # Thu thập field theo thứ tự; nếu file tới trước thì lưu tạm vào thư mục upload tạm rồi di chuyển
        staging_dir = _Path("models").resolve()
        staging_dir.mkdir(parents=True, exist_ok=True)

        while True:
            part = await reader.next()
            if part is None:
                break
            field_name = (part.name or "").strip().lower()
            if field_name == "target":
                target = (await part.text()).strip().lower()
            elif field_name == "avatar_id":
                avatar_id = (await part.text()).strip()
            elif field_name in ("file", "weights", "model_file"):
                orig_filename = sanitize_filename(part.filename or "weights.pth")
                staged_tmp = (staging_dir / f"upload_{int(_time.time() * 1000)}_{orig_filename}.tmp").resolve()
                with open(staged_tmp, "wb") as wf:
                    while True:
                        chunk = await part.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        wf.write(chunk)
                        total_bytes += len(chunk)
                file_received = True

        if not file_received or staged_tmp is None or total_bytes == 0:
            if staged_tmp and staged_tmp.is_file():
                staged_tmp.unlink()
            return web.json_response({"status": "error", "error": "Chưa nhận được file trọng số hợp lệ."}, status=400)

        resolved_target, dest_path = resolve_upload_dest(target or "wav2lip", orig_filename, avatar_id=avatar_id or None)
        tmp_path = _Path(str(dest_path) + ".tmp").resolve()
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(staged_tmp), str(tmp_path))
        staged_tmp = None

        res = await asyncio.to_thread(commit_uploaded_weight_sync, tmp_path, resolved_target, dest_path)
        return web.json_response(res)
    except ValueError as exc:
        for _tp in (staged_tmp, tmp_path):
            if _tp and _tp.is_file():
                try:
                    _tp.unlink()
                except OSError:
                    pass
        return web.json_response({"status": "error", "error": str(exc)}, status=400)
    except Exception as exc:
        for _tp in (staged_tmp, tmp_path):
            if _tp and _tp.is_file():
                try:
                    _tp.unlink()
                except OSError:
                    pass
        logger.error(f"[POST /api/models/upload] Lỗi: {exc}")
        return web.json_response({"status": "error", "error": f"Lỗi tải trọng số: {exc}"}, status=500)


async def api_models_activate(request: web.Request) -> web.Response:
    """
    POST /api/models/activate:
      - action='activate' (mặc định): chuyển đổi model CPU an toàn bằng lock, KHÔNG fallback âm thầm.
      - action='rollback': khôi phục trọng số từ bản sao lưu .bak.
    """
    from server.model_weights import activate_model_sync, rollback_weight_sync

    try:
        body = await request.json() if request.can_read_body else {}
    except Exception:
        return web.json_response({"status": "error", "error": "Dữ liệu JSON không hợp lệ."}, status=400)

    action = str(body.get("action") or "activate").strip().lower()
    avatar_id = str(body.get("avatar_id") or "").strip() or None
    apply_all = bool(body.get("apply_all", False))

    try:
        if action == "rollback":
            target = str(body.get("target") or body.get("model") or "wav2lip").strip().lower()
            res = await asyncio.to_thread(rollback_weight_sync, target, avatar_id)
            return web.json_response(res)
        model_key = str(body.get("model") or "").strip().lower()
        res = await asyncio.to_thread(activate_model_sync, model_key, avatar_id, apply_all)
        return web.json_response(res)
    except FileNotFoundError as exc:
        return web.json_response({"status": "error", "error": str(exc)}, status=404)
    except ValueError as exc:
        return web.json_response({"status": "error", "error": str(exc)}, status=400)
    except Exception as exc:
        logger.error(f"[POST /api/models/activate] Lỗi: {exc}")
        return web.json_response({"status": "error", "error": f"Lỗi kích hoạt/khôi phục model: {exc}"}, status=500)


def _register_extra_routes(app: web.Application):
    app.router.add_get("/health", api_health)
    app.router.add_get("/api/idle_video/{avatar_id}", api_idle_video)
    app.router.add_get("/api/global_config", api_global_config)
    app.router.add_get("/api/models/status", api_models_status)
    app.router.add_post("/api/models/upload", api_models_upload)
    app.router.add_post("/api/models/activate", api_models_activate)
    app.router.add_post("/api/sessions/cleanup", api_sessions_cleanup)
    app.router.add_post("/api/cache/clear", api_cache_clear)
    app.router.add_get("/api/tts/status", api_tts_status)
    app.router.add_get("/api/tts/voices", api_tts_voices)
    app.router.add_get("/v1/voices", api_tts_voices)
    app.router.add_post("/api/tts/clone", api_tts_clone_unified)
    app.router.add_post("/v1/audio/voices", api_tts_clone_unified)
    app.router.add_post("/api/tts/synthesize", api_tts_synthesize_unified)
    app.router.add_post("/v1/audio/speech", api_tts_synthesize_unified)
    app.router.add_get("/api/tts_defaults", api_tts_defaults)
    app.router.add_get("/api/sync_offset", api_sync_offset)
    app.router.add_post("/api/sync_offset", api_sync_offset)
    app.router.add_get("/api/record/{session_id}", api_record_download)
    app.router.add_get("/api/sessions", api_sessions_list)
    app.router.add_get("/sessions", api_sessions_list)
    app.router.add_get("/admin/sessions", api_sessions_list)
    app.router.add_get("/api/tasks", api_tasks_list)
    app.router.add_get("/api/virtualcam/status", api_virtualcam_status)
    app.router.add_get("/api/rtmp/status", api_rtmp_status)
    app.router.add_get("/api/avatar_voices", api_avatar_voices)
    app.router.add_post("/api/asr/transcribe", api_asr_transcribe)

    extra_pages = {
        "/asr": "web/asr/index.html",
        "/asr/index.html": "web/asr/index.html",
        "/avatar.html": "web/avatar.html",
        "/avatars.html": "web/avatars.html",
        "/admin.html": "web/admin.html",
        "/dashboard.html": "web/admin.html",
        "/admin-en.html": "web/admin-en.html",
        "/avatars-en.html": "web/avatars-en.html",
        "/avatar-en.html": "web/avatar-en.html",
        "/tts/index-en.html": "web/tts/index-en.html",
        "/webrtcapi.html": "web/webrtcapi.html",
        "/webrtcapi-asr.html": "web/webrtcapi-asr.html",
        "/rtmpapi.html": "web/rtmpapi.html",
        "/rtmpchat.html": "web/rtmpchat.html",
        "/rtcpushapi.html": "web/rtcpushapi.html",
        "/rtcpushchat.html": "web/rtcpushchat.html",
        "/index-whep.html": "web/index-whep.html",
        "/client.js": "web/client.js",
        "/whep.js": "web/whep.js",
        "/srs.sdk.js": "web/srs.sdk.js",
    }
    for route_path, file_path in extra_pages.items():
        if _Path(file_path).is_file():
            app.router.add_get(route_path, lambda req, fp=file_path: web.FileResponse(fp))
    if _Path("web/asr").is_dir():
        app.router.add_static("/asr/", path="web/asr", name="asr_static")
# === [END AUTO-ENABLED FEATURES] ===
