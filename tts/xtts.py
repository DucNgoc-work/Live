import asyncio
import hashlib
import os
import threading
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import aiohttp
import numpy as np

from registry import TTS_REGISTRY
from utils.audio import (
    decode_bytes_to_pcm16,
    normalize_audio,
    pcm16_to_wav_bytes,
    sanitize_pcm16_for_webrtc,
    trim_silence_pcm,
)
from utils.device import on_gpu_thread
from utils.logger import get_logger

logger = get_logger("XTTSTTS")

_LOCAL_ENGINE = None
_LOCAL_ENGINE_BACKEND = ""
_LOCAL_ONNX_ENGINE = None
_FORCE_ONNX_FALLBACK = False
_LOCAL_ENGINE_LOCK = threading.Lock()
_ONNX_LOCK = threading.Lock()
_CLONED_VOICE_CACHE: dict[tuple[str, int, int], str] = {}
_ONNX_VOICE_CACHE: dict[tuple[str, int, int], str] = {}


def _disable_vieneu_cudagraph(engine) -> None:
    """Tắt CUDA Graph toàn cục (use_fused / use_cudagraph) trong VieNeu v3 Turbo
    để không xung đột cudaErrorStreamCaptureInvalidated với luồng render avatar."""
    if os.getenv("VIENEU_ALLOW_CUDAGRAPH", "").strip() == "1":
        return
    os.environ["VIENEU_FUSED_FRAME"] = "0"
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    visited: set[int] = set()
    stack = [engine]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        for flag in ("use_fused", "use_cudagraph"):
            if hasattr(obj, flag):
                try:
                    setattr(obj, flag, False)
                except Exception:
                    pass
        for attr in ("_batch_engine", "batch_engine", "_serve_engine", "engine", "_engine"):
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in visited:
                stack.append(child)


@on_gpu_thread
def _load_vieneu_on_gpu():
    """Nạp singleton VieNeu-TTS cục bộ trên đúng luồng gpu-worker (đã tắt CUDA Graph)."""
    global _LOCAL_ENGINE, _LOCAL_ENGINE_BACKEND
    if _LOCAL_ENGINE is not None:
        return _LOCAL_ENGINE, _LOCAL_ENGINE_BACKEND

    if os.getenv("VIENEU_ALLOW_CUDAGRAPH", "").strip() != "1":
        os.environ["VIENEU_FUSED_FRAME"] = "0"
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    from vieneu import Vieneu

    force_backend = os.getenv("VIENEU_BACKEND", "").strip().lower()
    attempts = [force_backend] if force_backend else ["auto", "onnx"]
    last_exc = None
    for mode in attempts:
        try:
            engine = Vieneu() if mode in ("", "auto") else Vieneu(backend=mode)
            _disable_vieneu_cudagraph(engine)
            backend = str(getattr(engine, "backend", mode or "pytorch"))
            _LOCAL_ENGINE = engine
            _LOCAL_ENGINE_BACKEND = backend
            logger.info(
                f"Đã nạp VieNeu-TTS cục bộ (backend={backend}, cudagraph=off, sr={getattr(engine, 'sample_rate', 48000)}Hz)"
            )
            return _LOCAL_ENGINE, _LOCAL_ENGINE_BACKEND
        except Exception as exc:
            last_exc = exc
            logger.warning(f"Không nạp được VieNeu-TTS backend='{mode}': {exc}")

    raise RuntimeError(f"Không khởi tạo được VieNeu-TTS cục bộ: {last_exc}")


def _get_local_onnx_engine():
    """Khởi tạo singleton VieNeu-TTS chế độ ONNX CPU dự phòng (không dùng GPU/CUDA)."""
    global _LOCAL_ONNX_ENGINE
    with _ONNX_LOCK:
        if _LOCAL_ONNX_ENGINE is not None:
            return _LOCAL_ONNX_ENGINE
        from vieneu import Vieneu

        engine = Vieneu(backend="onnx")
        _LOCAL_ONNX_ENGINE = engine
        logger.warning(
            f"Đã kích hoạt VieNeu-TTS ONNX/CPU dự phòng (sr={getattr(engine, 'sample_rate', 48000)}Hz)."
        )
        return _LOCAL_ONNX_ENGINE


def _run_engine_infer(engine, text: str, wav_path: str, voice_key: tuple, cache: dict) -> np.ndarray:
    cached_name = cache.get(voice_key)
    audio = None
    if cached_name:
        try:
            audio = engine.infer(text, voice=cached_name)
        except Exception:
            cache.pop(voice_key, None)
            audio = None

    if audio is None:
        if hasattr(engine, "add_voice"):
            alias = "lt_" + hashlib.sha1(repr(voice_key).encode("utf-8")).hexdigest()[:12]
            try:
                engine.add_voice(alias, wav_path)
                cache[voice_key] = alias
                audio = engine.infer(text, voice=alias)
            except Exception as exc:
                logger.warning(f"add_voice thất bại ({exc}) -> dùng infer(ref_audio) trực tiếp.")
                audio = engine.infer(text, ref_audio=wav_path, denoise=True)
        else:
            audio = engine.infer(text, ref_audio=wav_path, denoise=True)
    return audio


@on_gpu_thread
def _infer_vieneu_on_gpu(text: str, wav_path: str, voice_key: tuple) -> tuple[np.ndarray, int, str]:
    """Chạy suy luận VieNeu PyTorch trên đúng luồng gpu-worker chung với model avatar."""
    engine, backend = _load_vieneu_on_gpu()
    _disable_vieneu_cudagraph(engine)
    sr = int(getattr(engine, "sample_rate", 48000) or 48000)
    audio = _run_engine_infer(engine, text, wav_path, voice_key, _CLONED_VOICE_CACHE)
    return audio, sr, backend


def _infer_vieneu_on_cpu_onnx(text: str, wav_path: str, voice_key: tuple) -> tuple[np.ndarray, int, str]:
    """Chạy suy luận VieNeu ONNX trên CPU (tách biệt hoàn toàn khỏi CUDA context)."""
    engine = _get_local_onnx_engine()
    sr = int(getattr(engine, "sample_rate", 48000) or 48000)
    with _ONNX_LOCK:
        audio = _run_engine_infer(engine, text, wav_path, voice_key, _ONNX_VOICE_CACHE)
    return audio, sr, "onnx"


def _is_cuda_conflict_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cuda", "capture", "out of memory", "cudnn", "cublas", "device-side assert"))


class XTTSTTS:
    """Clone giọng gốc nhân vật từ ref.wav: mặc định chạy VieNeu-TTS cục bộ trên GPU (CUDA),
    hoặc nối server ViXTTS / Coqui XTTS từ xa nếu cấu hình biến môi trường XTTS_URL."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        speaker_wav: str = "",
        voice: str = "",
        language: str = "auto",
        sample_rate: int = 48000,
    ):
        env_url = os.getenv("XTTS_URL", "").strip()
        raw_url = (server_url if server_url is not None else env_url).strip()
        self.server_url = raw_url.rstrip("/") if raw_url else ""
        self.speaker_wav = speaker_wav or voice
        self.voice = self.speaker_wav
        self.language = language
        self.sample_rate = sample_rate
        self.active_backend = "remote_xtts" if self.server_url else "local_vieneu"

    def get_active_backend(self) -> str:
        if self.server_url:
            return f"remote_xtts:{self.server_url}"
        return _LOCAL_ENGINE_BACKEND or self.active_backend

    def _resolve_wav(self, voice: str = "") -> str:
        candidate = (voice or self.speaker_wav or "").strip()
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
        if candidate:
            avatar_wav = Path("data/avatars") / candidate / "ref.wav"
            if avatar_wav.is_file():
                return str(avatar_wav.resolve())
        return candidate

    def _is_remote_server(self) -> bool:
        host = (urlparse(self.server_url).hostname or "").lower()
        return host not in ("", "127.0.0.1", "localhost", "::1")

    def _synthesize_local_sync(self, text: str, wav_path: str) -> bytes:
        global _FORCE_ONNX_FALLBACK
        st = os.stat(wav_path)
        voice_key = (wav_path, int(st.st_mtime), int(st.st_size))

        force_env = os.getenv("VIENEU_BACKEND", "").strip().lower()
        use_onnx = _FORCE_ONNX_FALLBACK or force_env == "onnx"
        if use_onnx:
            audio, sr, backend = _infer_vieneu_on_cpu_onnx(text, wav_path, voice_key)
        else:
            try:
                audio, sr, backend = _infer_vieneu_on_gpu(text, wav_path, voice_key)
            except Exception as exc:
                if not _is_cuda_conflict_error(exc):
                    raise
                logger.warning(
                    f"VieNeu-TTS GPU gặp lỗi CUDA ({exc}) -> tự động chuyển sang ONNX/CPU dự phòng để tiếp tục clone giọng."
                )
                with _LOCAL_ENGINE_LOCK:
                    _FORCE_ONNX_FALLBACK = True
                audio, sr, backend = _infer_vieneu_on_cpu_onnx(text, wav_path, voice_key)

        self.active_backend = f"vieneu_{backend}"
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise RuntimeError("VieNeu-TTS trả về âm thanh rỗng (0 mẫu).")
        arr = normalize_audio(arr, target_peak=0.88)
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        pcm16 = trim_silence_pcm(pcm16, sample_rate=sr, threshold_db=-40.0, keep_lead_ms=70, keep_trail_ms=130)
        pcm16 = sanitize_pcm16_for_webrtc(pcm16, sample_rate=sr, target_peak=0.88, fade_ms=5.0)
        return pcm16_to_wav_bytes(pcm16, sample_rate=sr)

    async def _synthesize_remote(self, text: str, wav_path: str) -> bytes:
        from auto_tts_lang import detect_lang

        lang = detect_lang(text) if self.language == "auto" else self.language
        timeout = aiohttp.ClientTimeout(total=60)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Nếu server XTTS ở máy khác (VD: Google Colab GPU), upload trực tiếp tệp ref.wav
            if self._is_remote_server() and wav_path and Path(wav_path).is_file():
                form = aiohttp.FormData()
                form.add_field("text", text)
                form.add_field("language", lang)
                form.add_field(
                    "speaker_wav",
                    Path(wav_path).read_bytes(),
                    filename=Path(wav_path).name,
                    content_type="audio/wav",
                )
                async with session.post(f"{self.server_url}/tts_clone", data=form) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    if resp.status != 404:
                        raise RuntimeError(f"XTTSTTS (/tts_clone) lỗi HTTP {resp.status}: {await resp.text()}")

            payload = {
                "text": text,
                "speaker_wav": wav_path,
                "language": lang,
            }
            async with session.post(f"{self.server_url}/tts_to_audio/", json=payload) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"XTTSTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Thiếu văn bản cần tổng hợp.")
        wav_path = self._resolve_wav(voice)
        if not wav_path or not Path(wav_path).is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp ref.wav để clone giọng: '{wav_path}'")

        if self.server_url:
            return await self._synthesize_remote(clean_text, wav_path)
        return await asyncio.to_thread(self._synthesize_local_sync, clean_text, wav_path)

    async def synthesize(self, text: str, voice: str = "") -> bytes:
        return await self.synthesize_bytes(text, voice=voice)

    async def synthesize_pcm(self, text: str, voice: str = "", target_rate: int = 48000) -> np.ndarray:
        raw = await self.synthesize_bytes(text, voice=voice)
        if not raw:
            return np.zeros(0, dtype=np.int16)
        return decode_bytes_to_pcm16(raw, target_rate=target_rate)


TTS_REGISTRY.register("xtts")(XTTSTTS)
