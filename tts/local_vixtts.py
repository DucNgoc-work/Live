"""
Module Voice Cloning viXTTS chạy trực tiếp IN-PROCESS bên trong tiến trình app.py (cổng 8030).
Không còn phụ thuộc server rời cổng 8020 hay 8091.

Tính năng:
  - Tự bổ sung venv_xtts/Lib/site-packages vào cuối sys.path nếu môi trường chính chưa cài coqui-tts.
  - Vá torchaudio.load (soundfile -> wave stdlib -> ffmpeg CLI) tránh lỗi libtorchcodec trên Windows.
  - Vá hỗ trợ tiếng Việt ('vi') cho VoiceBpeTokenizer của coqui-tts 0.28.0 (giữ nguyên dấu tiếng Việt).
  - Tách câu thuần Python (không cần spacy) và cache speaker latent theo (abs_path, mtime).
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import wave
from pathlib import Path

import numpy as np
import torch

from utils.logger import get_logger

logger = get_logger("LocalViXTTS")

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("COQUI_TOS_AGREED", "1")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL_DIR = str(_PROJECT_ROOT / "models" / "vixtts")

_LOAD_LOCK = threading.Lock()
_SYNTH_LOCK = threading.Lock()
_MODEL = None
_MODEL_SR = 24000
_DEVICE = "cpu"
_LOADING = False
_LAST_ERROR = ""
_LATENT_CACHE: dict[tuple[str, float], tuple] = {}
_TORCHAUDIO_PATCHED = False


def _ensure_tts_import_path() -> None:
    try:
        import TTS  # noqa: F401
        return
    except Exception:
        pass
    extra_site = _PROJECT_ROOT / "venv_xtts" / "Lib" / "site-packages"
    if extra_site.is_dir():
        extra_str = str(extra_site)
        if extra_str not in sys.path:
            sys.path.append(extra_str)


def _install_safe_torchaudio_load() -> None:
    """Tránh lỗi libtorchcodec (thiếu FFmpeg shared DLL trên Windows) khi torchaudio 2.11+ nạp file WAV."""
    global _TORCHAUDIO_PATCHED
    if _TORCHAUDIO_PATCHED:
        return
    try:
        import torchaudio
    except Exception:
        return

    def _safe_load(uri, *args, **kwargs):
        path = os.fspath(uri)
        # 1) Thử soundfile nếu có
        try:
            import soundfile as sf

            data, sr = sf.read(path, dtype="float32", always_2d=True)
            tensor = torch.from_numpy(data.T.copy())
            return tensor, int(sr)
        except Exception:
            pass

        # 2) Fallback stdlib wave (PCM 8/16/24/32-bit WAV, không cần DLL ngoài)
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
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "24000", "pipe:1"],
            capture_output=True,
            check=True,
        )
        arr = np.frombuffer(proc.stdout, dtype=np.float32).reshape(1, -1).copy()
        return torch.from_numpy(arr), 24000

    torchaudio.load = _safe_load
    _TORCHAUDIO_PATCHED = True


def _patch_vixtts_vietnamese(model) -> None:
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


def _split_vietnamese_clauses(text: str, soft_words: int = 20) -> list[tuple[str, int]]:
    """
    Tách văn bản tiếng Việt thành các vế thở tự nhiên CHỈ theo dấu câu:
    - Tách câu theo `. ? ! ; : …` -> nghỉ thở 380ms.
    - Chỉ khi câu dài hơn soft_words (mặc định 20 từ) mới tách mềm theo dấu `,` -> nghỉ thở 200ms.
    - Không cắt cứng theo số ký tự để tránh đứt giữa từ hoặc giữa cụm nghĩa.
    Trả về danh sách (clause_text, pause_ms_after).
    """
    cleaned = str(text or "").replace("\r", " ").replace("\n", " ")
    cleaned = cleaned.replace('"', "").replace("\u201c", "").replace("\u201d", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []

    # Tách câu theo dấu kết thúc câu
    sent_parts = [p.strip() for p in re.split(r"(?<=[.?!;:…])\s+", cleaned) if p.strip()]
    clauses: list[tuple[str, int]] = []
    for s_idx, sent in enumerate(sent_parts):
        is_last_sent = (s_idx == len(sent_parts) - 1)
        words = sent.split()
        if len(words) <= soft_words:
            clauses.append((sent, 0 if is_last_sent else 380))
            continue

        # Câu dài (> 20 từ) -> tách mềm theo dấu phẩy
        sub_parts = [p.strip() for p in re.split(r"(?<=,)\s+", sent) if p.strip()]
        if len(sub_parts) <= 1:
            clauses.append((sent, 0 if is_last_sent else 380))
            continue

        buf = ""
        sub_out: list[str] = []
        for sp in sub_parts:
            cand = f"{buf} {sp}".strip() if buf else sp
            if buf and len(cand.split()) > soft_words:
                sub_out.append(buf)
                buf = sp
            else:
                buf = cand
        if buf:
            sub_out.append(buf)

        for c_idx, ch in enumerate(sub_out):
            if c_idx < len(sub_out) - 1:
                clauses.append((ch, 200))
            else:
                clauses.append((ch, 0 if is_last_sent else 380))
    return clauses


def _trim_clause_silence(
    wav_arr: np.ndarray,
    sample_rate: int = 24000,
    keep_edge_ms: int = 80,
    rms_thresh: float = 0.008,
) -> np.ndarray:
    """
    Cắt khoảng lặng thừa quá dài ở đầu/cuối mỗi vế âm thanh từ viXTTS,
    nhưng giữ lại ~80ms padding mềm để không bị cụt phụ âm đầu (b, p, m, t).
    """
    arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
    if arr.size < 256:
        return arr
    win = max(1, int(round(sample_rate * 0.015)))  # cửa sổ 15ms
    n_win = arr.size // win
    if n_win < 2:
        return arr
    frames = arr[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(rms >= rms_thresh)
    if active.size == 0:
        return arr
    pad_samples = max(0, int(round(sample_rate * keep_edge_ms / 1000.0)))
    start = max(0, int(active[0]) * win - pad_samples)
    end = min(arr.size, (int(active[-1]) + 1) * win + pad_samples)
    out = arr[start:end].copy()
    # Fade mềm 10ms ở 2 đầu tránh tiếng tách
    fade = min(out.size // 4, max(1, int(round(sample_rate * 0.010))))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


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
    abs_p = str(Path(wav_path).resolve())
    mtime = os.path.getmtime(abs_p)
    key = (abs_p, mtime)
    cached = _LATENT_CACHE.get(key)
    if cached is not None:
        return cached
    logger.info(f"[LocalViXTTS] Đang trích xuất speaker latent cho '{os.path.basename(abs_p)}'...")
    latents = _MODEL.get_conditioning_latents(audio_path=[abs_p])
    if len(_LATENT_CACHE) > 32:
        _LATENT_CACHE.clear()
    _LATENT_CACHE[key] = latents
    return latents


def ensure_loaded(model_dir: str = "", default_speaker_wav: str = "") -> bool:
    """Nạp singleton viXTTS in-process (an toàn đa luồng)."""
    global _MODEL, _MODEL_SR, _DEVICE, _LOADING, _LAST_ERROR
    if _MODEL is not None:
        return True

    with _LOAD_LOCK:
        if _MODEL is not None:
            return True
        _LOADING = True
        _LAST_ERROR = ""
        try:
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            os.environ.setdefault("COQUI_TOS_AGREED", "1")
            _ensure_tts_import_path()
            _install_safe_torchaudio_load()

            target_dir = Path(model_dir or _DEFAULT_MODEL_DIR)
            if not target_dir.is_absolute():
                target_dir = _PROJECT_ROOT / target_dir
            required_ok = all((target_dir / fn).is_file() for fn in ("model.pth", "config.json", "vocab.json"))
            if not required_ok:
                logger.info(f"[LocalViXTTS] Chưa đủ file tại {target_dir} -> đang tải capleaf/viXTTS...")
                from huggingface_hub import snapshot_download

                target_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id="capleaf/viXTTS",
                    local_dir=str(target_dir),
                    allow_patterns=["config.json", "model.pth", "vocab.json"],
                )

            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts

            _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"[LocalViXTTS] Đang nạp viXTTS in-process từ {target_dir} trên {_DEVICE.upper()}...")
            t0 = time.perf_counter()
            cfg = XttsConfig()
            cfg.load_json(str(target_dir / "config.json"))
            model = Xtts(cfg) if "config" in Xtts.__init__.__code__.co_varnames else Xtts.init_from_config(cfg)
            vocab_file = target_dir / "vocab.json"
            model.load_checkpoint(
                cfg,
                checkpoint_dir=str(target_dir),
                vocab_path=str(vocab_file) if vocab_file.is_file() else None,
                use_deepspeed=False,
                eval=True,
            )
            _patch_vixtts_vietnamese(model)
            model.to(_DEVICE)
            _MODEL = model
            _MODEL_SR = int(getattr(cfg.audio, "output_sample_rate", 24000) or 24000)
            logger.info(
                f"[LocalViXTTS] Sẵn sàng in-process ({_MODEL_SR}Hz, {_DEVICE.upper()}) sau {time.perf_counter() - t0:.1f}s!"
            )

            if default_speaker_wav and os.path.isfile(default_speaker_wav):
                try:
                    _get_latents(default_speaker_wav)
                    logger.info(f"[LocalViXTTS] Đã cache sẵn giọng mẫu: {os.path.basename(default_speaker_wav)}")
                except Exception as exc:
                    logger.warning(f"[LocalViXTTS] Cảnh báo prewarm latent: {exc}")
            return True
        except Exception as exc:
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            try:
                traceback.print_exc()
            except Exception:
                pass
            logger.error(f"[LocalViXTTS] Lỗi nạp model in-process: {traceback.format_exc()}")
            return False
        finally:
            _LOADING = False


def get_status() -> dict:
    return {
        "status": "ok" if _MODEL is not None else ("loading" if _LOADING else "idle"),
        "ready": _MODEL is not None,
        "loading": _LOADING,
        "mode": "in_process",
        "model": "vixtts",
        "device": _DEVICE,
        "sample_rate": _MODEL_SR,
        "cached_speakers": len(_LATENT_CACHE),
        "error": _LAST_ERROR,
    }


def _validate_speaker_wav(wav_path: str) -> str:
    """Chuẩn hóa đường dẫn Windows (Path.resolve) và kiểm tra file WAV đầu vào hợp lệ (>1024B)."""
    if not wav_path or not str(wav_path).strip():
        raise FileNotFoundError("Thiếu đường dẫn file giọng mẫu speaker_wav.")
    p = Path(str(wav_path).strip()).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy file giọng mẫu: {p}")
    sz = p.stat().st_size
    if sz <= 1024:
        raise ValueError(f"File giọng mẫu quá nhỏ ({sz} bytes): {p}")
    try:
        with wave.open(str(p), "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            nf = wf.getnframes()
        if sr <= 0 or ch <= 0 or nf <= 0:
            raise ValueError(f"Thông số WAV không hợp lệ (sr={sr}, ch={ch}, nframes={nf}): {p}")
    except wave.Error as exc:
        raise ValueError(f"File giọng mẫu lỗi header WAV ({exc}): {p}") from exc
    return str(p)


def synthesize_wav_bytes(text: str, speaker_wav: str, language: str = "vi") -> bytes:
    """Tổng hợp WAV PCM 16-bit mono 24kHz trực tiếp bằng viXTTS nội bộ (không qua HTTP)."""
    clean_text = str(text or "").strip()
    if not clean_text:
        raise ValueError("Thiếu nội dung text cần tổng hợp.")
    wav_path = _validate_speaker_wav(speaker_wav)

    if not ensure_loaded(default_speaker_wav=wav_path):
        raise RuntimeError(f"Không nạp được viXTTS in-process: {_LAST_ERROR or 'unknown error'}")

    lang = (language or "vi").strip().lower()
    if lang == "auto":
        try:
            from auto_tts_lang import detect_lang
            lang = detect_lang(clean_text)
        except Exception:
            lang = "vi"
    if lang == "zh":
        lang = "zh-cn"
    if lang not in ("vi", "en", "zh-cn", "ja", "ko", "fr", "de", "es"):
        lang = "vi"

    clauses = _split_vietnamese_clauses(clean_text, soft_words=20)
    if not clauses:
        raise ValueError("Văn bản rỗng sau khi chuẩn hóa.")

    t0 = time.perf_counter()
    try:
        with _SYNTH_LOCK:
            gpt_cond_latent, speaker_embedding = _get_latents(wav_path)
            wav_parts: list[np.ndarray] = []
            for idx, (clause_txt, pause_ms_after) in enumerate(clauses):
                out = _MODEL.inference(
                    text=clause_txt,
                    language=lang,
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=0.68,
                    length_penalty=1.0,
                    repetition_penalty=4.5,
                    top_k=50,
                    top_p=0.85,
                    speed=0.97,
                    enable_text_splitting=False,
                )
                part_wav = np.asarray(out["wav"], dtype=np.float32).reshape(-1)
                part_wav = _trim_clause_silence(part_wav, sample_rate=_MODEL_SR, keep_edge_ms=80)
                if part_wav.size:
                    wav_parts.append(part_wav)
                    if pause_ms_after > 0 and idx < len(clauses) - 1:
                        wav_parts.append(np.zeros(int(round(_MODEL_SR * pause_ms_after / 1000.0)), dtype=np.float32))
            wav_arr = np.concatenate(wav_parts, axis=0) if wav_parts else np.zeros(0, dtype=np.float32)

        if wav_arr.size == 0:
            raise RuntimeError("viXTTS trả về mảng âm thanh rỗng (0 mẫu).")
        wav_bytes = _wav_float_to_bytes(wav_arr, sample_rate=_MODEL_SR)
        if len(wav_bytes) <= 256 or not wav_bytes.startswith(b"RIFF"):
            raise RuntimeError(f"viXTTS trả về header WAV không hợp lệ ({len(wav_bytes)} bytes).")

        dt = time.perf_counter() - t0
        dur = len(wav_arr) / float(_MODEL_SR) if _MODEL_SR else 0.0
        logger.info(
            f"[LocalViXTTS] OK ({lang}, {dur:.2f}s audio, {dt:.2f}s) ref={os.path.basename(wav_path)}"
        )
        return wav_bytes
    except Exception:
        try:
            traceback.print_exc()
        except Exception:
            pass
        logger.error(f"[LocalViXTTS] Lỗi synthesize_wav_bytes:\n{traceback.format_exc()}")
        raise
