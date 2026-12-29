"""
Local Voice Cloning TTS Server chuẩn viXTTS (tiếng Việt) / XTTS v2 (tương thích 100% tts/xtts.py của LiveTalking).
Chạy trên Windows CPU hoặc NVIDIA GPU tại http://127.0.0.1:8020 trong môi trường riêng venv_xtts.

Tính năng tối ưu:
  - Mặc định dùng model `capleaf/viXTTS` (tinh chỉnh riêng cho tiếng Việt) tự tải về `models/vixtts/`.
  - Hỗ trợ cache latent giọng mẫu (gpt_cond_latent, speaker_embedding) theo (đường dẫn wav, mtime)
    giúp đọc nhiều câu liên tiếp trên CPU nhanh hơn rõ rệt.
  - Hỗ trợ đầy đủ CORS + /health + /tts_to_audio/ + /tts_clone.
"""
import argparse
import asyncio
import io
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import wave
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("COQUI_TOS_AGREED", "1")
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
import torch
from aiohttp import web


def _install_safe_torchaudio_load():
    """Tránh lỗi libtorchcodec (thiếu FFmpeg shared DLL trên Windows) khi torchaudio 2.11+ nạp file WAV."""
    try:
        import torchaudio
    except Exception:
        return

    def _safe_load(uri, *args, **kwargs):
        path = os.fspath(uri)
        # 1) Thử soundfile nếu có (hỗ trợ WAV/FLAC/OGG)
        try:
            import soundfile as sf

            data, sr = sf.read(path, dtype="float32", always_2d=True)
            tensor = torch.from_numpy(data.T.copy())
            return tensor, int(sr)
        except Exception:
            pass

        # 2) Fallback stdlib wave (PCM 16/24/32-bit WAV, không phụ thuộc DLL ngoài)
        try:
            with wave.open(path, "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sw == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sw == 3:
                b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                vals = (
                    b[:, 0].astype(np.int32)
                    | (b[:, 1].astype(np.int32) << 8)
                    | (b[:, 2].astype(np.int32) << 16)
                )
                vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
                arr = vals.astype(np.float32) / 8388608.0
            else:
                raise ValueError(f"Unsupported sample width: {sw}")
            arr = arr.reshape(-1, ch).T.copy()
            return torch.from_numpy(arr), int(sr)
        except Exception:
            pass

        # 3) Fallback ffmpeg CLI cho định dạng khác (mp3, m4a, ...)
        import subprocess

        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "24000", "pipe:1"],
            capture_output=True,
            check=True,
        )
        arr = np.frombuffer(proc.stdout, dtype=np.float32).reshape(1, -1).copy()
        return torch.from_numpy(arr), 24000

    torchaudio.load = _safe_load


_install_safe_torchaudio_load()

_MODEL = None
_MODEL_MODE = ""  # "vixtts" | "coqui_api"
_MODEL_SR = 24000
_DEFAULT_SPEAKER_WAV = ""
_DEVICE = "cpu"
_SYNTH_LOCK = threading.Lock()
_LATENT_CACHE: dict[tuple[str, float], tuple] = {}

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
}


def _patch_vixtts_vietnamese(model):
    """Bổ sung hỗ trợ ngôn ngữ 'vi' cho VoiceBpeTokenizer của coqui-tts 0.28.0."""
    tok = getattr(model, "tokenizer", None)
    if tok is None:
        return
    if hasattr(tok, "char_limits") and isinstance(tok.char_limits, dict):
        tok.char_limits.setdefault("vi", 250)
        tok.char_limits.setdefault("vi-vn", 250)

    orig_preprocess = getattr(tok, "preprocess_text", None)
    if orig_preprocess is not None and not getattr(tok, "_vixtts_vi_patched", False):
        def _vi_preprocess(txt, lang):
            norm_lang = (lang or "").strip().lower()
            if norm_lang == "vi" or norm_lang.startswith("vi-"):
                cleaned = str(txt or "").replace('"', "").replace("\u201c", "").replace("\u201d", "")
                cleaned = cleaned.lower()
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                return cleaned
            return orig_preprocess(txt, lang)

        tok.preprocess_text = _vi_preprocess
        tok._vixtts_vi_patched = True


def _split_text_chunks(text: str, max_chars: int = 220) -> list[str]:
    """Tách câu thuần Python (không cần spacy) để tránh KeyError/ImportError trên coqui-tts."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    parts = [p.strip() for p in re.split(r"(?<=[.!?;:…])\s+", cleaned) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for part in parts:
        if not cur:
            cur = part
        elif len(cur) + 1 + len(part) <= max_chars:
            cur = f"{cur} {part}"
        else:
            chunks.append(cur)
            cur = part
    if cur:
        chunks.append(cur)

    final_chunks: list[str] = []
    for ch in chunks:
        if len(ch) <= max_chars:
            final_chunks.append(ch)
            continue
        sub_parts = [s.strip() for s in re.split(r"(?<=,)\s+", ch) if s.strip()]
        sub_cur = ""
        for sp in sub_parts:
            if not sub_cur:
                sub_cur = sp
            elif len(sub_cur) + 1 + len(sp) <= max_chars:
                sub_cur = f"{sub_cur} {sp}"
            else:
                final_chunks.append(sub_cur)
                sub_cur = sp
        if sub_cur:
            for i in range(0, len(sub_cur), max_chars):
                seg = sub_cur[i : i + max_chars].strip()
                if seg:
                    final_chunks.append(seg)
    return final_chunks


def _load_vixtts(model_dir: str, device: str):
    global _MODEL, _MODEL_MODE, _MODEL_SR
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    target_dir = Path(model_dir)
    required_ok = all((target_dir / fn).is_file() for fn in ("model.pth", "config.json", "vocab.json"))
    if not required_ok:
        print(f"[XTTS Server] Chưa đủ file tại {target_dir} -> đang tải capleaf/viXTTS từ HuggingFace (1 lần duy nhất)...", flush=True)
        from huggingface_hub import snapshot_download

        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="capleaf/viXTTS",
            local_dir=str(target_dir),
            allow_patterns=["config.json", "model.pth", "vocab.json"],
        )

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    vocab_file = target_dir / "vocab.json"
    print(f"[XTTS Server] Đang nạp viXTTS từ {target_dir} trên {device.upper()}...", flush=True)
    cfg = XttsConfig()
    cfg.load_json(str(target_dir / "config.json"))
    model = Xtts.init_from_config(cfg)
    model.load_checkpoint(
        cfg,
        checkpoint_dir=str(target_dir),
        vocab_path=str(vocab_file) if vocab_file.is_file() else None,
        use_deepspeed=False,
        eval=True,
    )
    _patch_vixtts_vietnamese(model)
    model.to(device)
    _MODEL = model
    _MODEL_MODE = "vixtts"
    _MODEL_SR = int(getattr(cfg.audio, "output_sample_rate", 24000) or 24000)
    print(f"[XTTS Server] Đã sẵn sàng viXTTS ({_MODEL_SR}Hz) trên {device.upper()}!", flush=True)

    # Làm nóng trước speaker latent của nhân vật mặc định để câu /human đầu tiên nhanh hơn
    if _DEFAULT_SPEAKER_WAV and os.path.isfile(_DEFAULT_SPEAKER_WAV):
        try:
            _get_latents(_DEFAULT_SPEAKER_WAV)
            print(f"[XTTS Server] Đã cache sẵn giọng mẫu: {os.path.basename(_DEFAULT_SPEAKER_WAV)}", flush=True)
        except Exception as exc:
            print(f"[XTTS Server] Cảnh báo prewarm latent: {exc}", flush=True)


def _load_coqui_api(model_name: str, device: str):
    global _MODEL, _MODEL_MODE, _MODEL_SR
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    from TTS.api import TTS  # type: ignore

    print(f"[XTTS Server] Đang nạp {model_name} trên {device.upper()}...")
    _MODEL = TTS(model_name).to(device)
    _MODEL_MODE = "coqui_api"
    _MODEL_SR = int(getattr(getattr(_MODEL, "synthesizer", None), "output_sample_rate", 24000) or 24000)
    print(f"[XTTS Server] Đã sẵn sàng {model_name} ({_MODEL_SR}Hz) trên {device.upper()}!")


def _wav_float_to_bytes(wav_arr: np.ndarray, sample_rate: int = 24000) -> bytes:
    arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _get_latents(wav_path: str):
    abs_p = os.path.abspath(wav_path)
    mtime = os.path.getmtime(abs_p)
    key = (abs_p, mtime)
    cached = _LATENT_CACHE.get(key)
    if cached is not None:
        return cached
    print(f"[XTTS Server] Đang trích xuất speaker latent cho '{os.path.basename(abs_p)}'...")
    latents = _MODEL.get_conditioning_latents(audio_path=[abs_p])
    if len(_LATENT_CACHE) > 24:
        _LATENT_CACHE.clear()
    _LATENT_CACHE[key] = latents
    return latents


def _synthesize_sync(text: str, speaker_wav: str, language: str) -> bytes:
    if _MODEL is None:
        raise RuntimeError("Model Voice Cloning chưa được nạp.")
    wav_path = speaker_wav if (speaker_wav and os.path.isfile(speaker_wav)) else _DEFAULT_SPEAKER_WAV
    if not wav_path or not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Không tìm thấy file giọng mẫu: {wav_path}")

    lang = (language or "vi").strip().lower()
    if lang == "zh":
        lang = "zh-cn"
    if lang not in ("vi", "en", "zh-cn", "ja", "ko", "fr", "de", "es"):
        lang = "vi"

    t0 = time.perf_counter()
    with _SYNTH_LOCK:
        if _MODEL_MODE == "vixtts":
            gpt_cond_latent, speaker_embedding = _get_latents(wav_path)
            chunks = _split_text_chunks(text, max_chars=220)
            if not chunks:
                raise ValueError("Văn bản rỗng sau khi chuẩn hóa.")
            pause = np.zeros(int(_MODEL_SR * 0.08), dtype=np.float32)
            wav_parts: list[np.ndarray] = []
            for idx, chunk in enumerate(chunks):
                out = _MODEL.inference(
                    text=chunk,
                    language=lang,
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=0.65,
                    length_penalty=1.0,
                    repetition_penalty=5.0,
                    top_k=50,
                    top_p=0.85,
                    enable_text_splitting=False,
                )
                part_wav = np.asarray(out["wav"], dtype=np.float32).reshape(-1)
                if part_wav.size:
                    if wav_parts and idx > 0:
                        wav_parts.append(pause)
                    wav_parts.append(part_wav)
            wav_arr = np.concatenate(wav_parts, axis=0) if wav_parts else np.zeros(0, dtype=np.float32)
        else:
            wav_arr = np.asarray(_MODEL.tts(text=text, speaker_wav=wav_path, language=lang), dtype=np.float32)

    dt = time.perf_counter() - t0
    print(f"[XTTS Server] OK ({_MODEL_MODE}, {lang}, {len(wav_arr)/_MODEL_SR:.2f}s audio, {dt:.2f}s) ref={os.path.basename(wav_path)}")
    return _wav_float_to_bytes(wav_arr, sample_rate=_MODEL_SR)


async def handle_options(request: web.Request) -> web.Response:
    return web.Response(status=204, headers=CORS_HEADERS)


async def handle_docs(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "service": "LiveTalking viXTTS Voice Cloning Server",
            "status": "ok",
            "ready": _MODEL is not None,
            "model": _MODEL_MODE,
            "device": _DEVICE,
            "sample_rate": _MODEL_SR,
            "cached_speakers": len(_LATENT_CACHE),
            "endpoints": {
                "GET /health": "Trạng thái sẵn sàng của server",
                "GET /docs": "Thông tin tài liệu API",
                "POST /tts_to_audio/": "JSON {text, speaker_wav, language} -> audio/wav",
                "POST /tts_clone": "Multipart {text, speaker_wav, language} -> audio/wav",
            },
        },
        headers=CORS_HEADERS,
    )


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "status": "ok",
            "ready": _MODEL is not None,
            "model": _MODEL_MODE,
            "device": _DEVICE,
            "cached_speakers": len(_LATENT_CACHE),
        },
        headers=CORS_HEADERS,
    )


async def handle_tts_to_audio(request: web.Request) -> web.Response:
    body = await request.json()
    text = str(body.get("text") or "").strip()
    speaker_wav = str(body.get("speaker_wav") or _DEFAULT_SPEAKER_WAV).strip()
    language = str(body.get("language") or "vi").strip()
    if not text:
        return web.json_response({"error": "Thiếu text"}, status=400, headers=CORS_HEADERS)
    try:
        wav_bytes = await asyncio.to_thread(_synthesize_sync, text, speaker_wav, language)
        return web.Response(body=wav_bytes, content_type="audio/wav", headers=CORS_HEADERS)
    except Exception as exc:
        print(f"[XTTS Server] LỖI /tts_to_audio/: {exc}", flush=True)
        traceback.print_exc()
        return web.json_response({"error": str(exc)}, status=500, headers=CORS_HEADERS)


async def handle_tts_clone(request: web.Request) -> web.Response:
    reader = await request.multipart()
    text = ""
    language = "vi"
    tmp_wav = ""
    try:
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "text":
                text = (await part.text()).strip()
            elif part.name == "language":
                language = (await part.text()).strip()
            elif part.name == "speaker_wav":
                data = await part.read(decode=False)
                fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                Path(tmp_wav).write_bytes(data)
        if not text:
            return web.json_response({"error": "Thiếu text"}, status=400, headers=CORS_HEADERS)
        wav_bytes = await asyncio.to_thread(_synthesize_sync, text, tmp_wav or _DEFAULT_SPEAKER_WAV, language)
        return web.Response(body=wav_bytes, content_type="audio/wav", headers=CORS_HEADERS)
    except Exception as exc:
        print(f"[XTTS Server] LỖI /tts_clone: {exc}", flush=True)
        traceback.print_exc()
        return web.json_response({"error": str(exc)}, status=500, headers=CORS_HEADERS)
    finally:
        if tmp_wav and os.path.isfile(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def main():
    global _DEFAULT_SPEAKER_WAV, _DEVICE
    parser = argparse.ArgumentParser(description="Local viXTTS / XTTS v2 Voice Cloning Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--model", default="vixtts", help="vixtts (mặc định, tối ưu tiếng Việt) hoặc tên model Coqui TTS")
    parser.add_argument("--model_dir", default="models/vixtts", help="Thư mục lưu checkpoint viXTTS")
    parser.add_argument("--speaker_wav", default="data/avatars/chinh/ref_voice.wav")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--pause_on_error", action="store_true", help="Giữ cửa sổ console mở khi gặp lỗi")
    args = parser.parse_args()

    try:
        _DEFAULT_SPEAKER_WAV = os.path.abspath(args.speaker_wav)
        _DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if _DEVICE == "cpu":
            try:
                torch.set_num_threads(os.cpu_count() or 4)
            except Exception:
                pass

        if args.model.strip().lower() in ("vixtts", "capleaf/vixtts"):
            _load_vixtts(args.model_dir, _DEVICE)
        else:
            _load_coqui_api(args.model, _DEVICE)

        app = web.Application()
        app.router.add_get("/", handle_docs)
        app.router.add_get("/docs", handle_docs)
        app.router.add_get("/health", handle_health)
        app.router.add_options("/tts_to_audio/", handle_options)
        app.router.add_post("/tts_to_audio/", handle_tts_to_audio)
        app.router.add_options("/tts_clone", handle_options)
        app.router.add_post("/tts_clone", handle_tts_clone)
        print(f"[XTTS Server] Đang lắng nghe tại http://{args.host}:{args.port} (model={_MODEL_MODE}, ref={_DEFAULT_SPEAKER_WAV})", flush=True)
        web.run_app(app, host=args.host, port=args.port)
    except Exception:
        print("\n[XTTS Server] LỖI KHỞI ĐỘNG:", flush=True)
        traceback.print_exc()
        if args.pause_on_error and sys.stdin and sys.stdin.isatty():
            try:
                input("\nNhấn Enter để đóng cửa sổ...")
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()
