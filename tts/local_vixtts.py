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
import warnings
import wave
from pathlib import Path

import numpy as np
import torch

from utils.logger import get_logger
from utils.text_split import split_text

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
_LAST_TTS_METRICS: dict = {}
_LATENT_CACHE: dict[tuple[str, float], tuple] = {}
_TORCHAUDIO_PATCHED = False

# Tham số giọng. TTS_VERSION nằm trong khóa cache .wav nên đổi tham số thì phải tăng số này.
TTS_VERSION = "v4"
TTS_SPEED = 0.94
TTS_TEMPERATURE = 0.55
TTS_REPETITION_PENALTY = 2.0
KEEP_LEAD_MS = 60
KEEP_TRAIL_MS = 120
# Khoảng lặng thêm vào hai đầu của cả câu sau khi cắt lặng, để lúc nối video câu sau không bị mất âm đầu
PAD_LEAD_MS = 60
PAD_TRAIL_MS = 100


class LanguagePackMissingError(RuntimeError):
    """Thiếu gói phụ của riêng một ngôn ngữ. viXTTS vẫn chạy bình thường với các ngôn ngữ khác."""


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


def _collapse_internal_silence(
    wav_arr: np.ndarray,
    sample_rate: int = 24000,
    rms_thresh: float = 0.015,
    max_gap_sec: float = 0.45,
    keep_gap_sec: float = 0.18,
) -> np.ndarray:
    """Thu gọn khoảng lặng bất thường >0.45s ở giữa câu (lỗi ngắt gãy GPT-2 của viXTTS) về ~0.18s tự nhiên."""
    arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
    win = max(1, int(round(sample_rate * 0.015)))
    n_win = arr.size // win
    if n_win < 10:
        return arr
    frames = arr[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    is_sil = rms < rms_thresh
    max_sil_w = max(1, int(round(max_gap_sec / 0.015)))
    keep_sil_w = max(1, int(round(keep_gap_sec / 0.015)))

    pieces: list[np.ndarray] = []
    i = 0
    while i < n_win:
        if not is_sil[i]:
            j = i
            while j < n_win and not is_sil[j]:
                j += 1
            pieces.append(arr[i * win : j * win])
            i = j
        else:
            j = i
            while j < n_win and is_sil[j]:
                j += 1
            if (j - i) > max_sil_w and i > 0 and j < n_win:
                half = keep_sil_w // 2
                pieces.append(arr[i * win : (i + half) * win])
                pieces.append(arr[(j - (keep_sil_w - half)) * win : j * win])
            else:
                pieces.append(arr[i * win : j * win])
            i = j
    if n_win * win < arr.size:
        pieces.append(arr[n_win * win :])
    return np.concatenate(pieces, axis=0) if pieces else arr


def _trim_clause_silence(
    wav_arr: np.ndarray,
    sample_rate: int = 24000,
    keep_lead_ms: int = KEEP_LEAD_MS,
    keep_trail_ms: int = KEEP_TRAIL_MS,
    rms_thresh: float | None = None,
) -> np.ndarray:
    """
    VAD/Energy trim mạnh tay cắt sạch khoảng im lặng thừa đầu (>60ms) và cuối (>120ms),
    thu gọn khoảng lặng giữa câu bất thường (>0.45s -> 0.18s) và giữ fade-in/out mềm 15ms.
    """
    arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
    if arr.size < 256:
        return arr
    win = max(1, int(round(sample_rate * 0.015)))  # 15ms
    n_win = arr.size // win
    if n_win < 2:
        return arr
    frames = arr[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    p90 = float(np.percentile(rms, 90)) if rms.size else 0.0
    thresh = float(rms_thresh) if rms_thresh is not None else max(0.018, 0.08 * p90)
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return arr
    lead_pad = max(0, int(round(sample_rate * keep_lead_ms / 1000.0)))
    trail_pad = max(0, int(round(sample_rate * keep_trail_ms / 1000.0)))
    start = max(0, int(active[0]) * win - lead_pad)
    end = min(arr.size, (int(active[-1]) + 1) * win + trail_pad)
    out = arr[start:end].copy()
    out = _collapse_internal_silence(out, sample_rate=sample_rate, rms_thresh=thresh, max_gap_sec=0.45, keep_gap_sec=0.18)
    fade = min(out.size // 4, max(1, int(round(sample_rate * 0.015))))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def _has_pypinyin() -> bool:
    import importlib.util

    return importlib.util.find_spec("pypinyin") is not None


def _wav_float_to_bytes(wav_arr: np.ndarray, sample_rate: int = 24000, target_peak: float = 0.90) -> bytes:
    arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1e-4:
        arr = arr * (float(target_peak) / peak)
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


def _load_checkpoint_mmap(model_path) -> dict:
    """
    state_dict trỏ thẳng vào tệp qua ánh xạ CHỈ ĐỌC. torch.load(mmap=True) dùng copy-on-write nên trên Windows
    vẫn bị tính đủ 1.8GB bộ nhớ ảo; ánh xạ chỉ đọc thì không.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    try:
        with FakeTensorMode():
            fake = torch.load(str(model_path), map_location="cpu", weights_only=False)["model"]
        data = np.memmap(str(model_path), dtype=np.uint8, mode="r")
        out = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # mảng chỉ đọc: load_state_dict chỉ sao chép từ đây ra
            for name, t in fake.items():
                begin = int(t.untyped_storage()._checkpoint_offset) + t.storage_offset() * t.element_size()
                if t.numel() == 0 or not t.is_contiguous() or begin % t.element_size():
                    raise ValueError(f"tensor {name} không đọc trực tiếp được")
                flat = torch.from_numpy(data[begin:begin + t.numel() * t.element_size()])
                out[name] = flat.view(t.dtype).view(tuple(t.shape))
        return out
    except Exception as exc:
        logger.warning(f"[LocalViXTTS] Không ánh xạ được {model_path} ({exc}); nạp theo cách thường, tốn RAM hơn.")
        return torch.load(str(model_path), map_location="cpu", weights_only=False)["model"]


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
            # Coqui dựng toàn bộ mạng 2 lần (trong __init__ rồi lại trong load_checkpoint) và giữ thêm bản sao
            # checkpoint: đỉnh RAM 6.3GB, máy 16GB cạn bộ nhớ ảo và tiến trình chết mà không ghi lỗi nào.
            model._load_checkpoint = _load_checkpoint_mmap
            if getattr(model, "gpt", None) is not None and getattr(model, "hifigan_decoder", None) is not None:
                model.init_models = lambda: None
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
        "languages": {"vi": True, "en": True, "zh-cn": _has_pypinyin()},
        "cached_speakers": len(_LATENT_CACHE),
        "error": _LAST_ERROR,
    }


def get_last_tts_metrics() -> dict:
    return dict(_LAST_TTS_METRICS)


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


def _max_clause_seconds(text: str, lang: str) -> float:
    """Độ dài tối đa hợp lý của một mảnh tiếng Việt; 0 = không kiểm tra (số và ngôn ngữ khác khó đoán theo số chữ)."""
    if lang != "vi" or any(c.isdigit() for c in text):
        return 0.0
    return 1.3 + 0.55 * len(text.split())


def _infer_clause(text: str, lang: str, gpt_cond_latent, speaker_embedding) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (âm thanh thô, âm thanh đã cắt lặng) của một mảnh câu."""
    out = _MODEL.inference(
        text=text,
        language=lang,
        gpt_cond_latent=gpt_cond_latent,
        speaker_embedding=speaker_embedding,
        temperature=TTS_TEMPERATURE,
        length_penalty=1.0,
        repetition_penalty=TTS_REPETITION_PENALTY,
        top_k=45,
        top_p=0.82,
        speed=TTS_SPEED,
        enable_text_splitting=False,
    )
    raw = np.asarray(out["wav"], dtype=np.float32).reshape(-1)
    return raw, _trim_clause_silence(raw, sample_rate=_MODEL_SR)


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

    if lang == "zh-cn" and not _has_pypinyin():
        raise LanguagePackMissingError(
            "Thiếu gói pypinyin để đọc tiếng Trung (zh-cn). Chạy: venv\\Scripts\\python -m pip install pypinyin. "
            "Tiếng Việt và tiếng Anh không bị ảnh hưởng."
        )

    clauses = split_text(clean_text)
    if not clauses:
        raise ValueError("Văn bản rỗng sau khi chuẩn hóa.")

    t0 = time.perf_counter()
    try:
        raw_total_samples = 0
        with _SYNTH_LOCK:
            gpt_cond_latent, speaker_embedding = _get_latents(wav_path)
            wav_parts: list[np.ndarray] = []
            for idx, (clause_txt, pause_ms_after) in enumerate(clauses):
                part_raw, part_wav = _infer_clause(clause_txt, lang, gpt_cond_latent, speaker_embedding)
                limit_s = _max_clause_seconds(clause_txt, lang)
                if limit_s and part_wav.size > limit_s * _MODEL_SR:
                    # viXTTS hay đọc thừa ở câu rất ngắn: tổng hợp lại một lần và lấy bản ngắn hơn
                    raw2, wav2 = _infer_clause(clause_txt, lang, gpt_cond_latent, speaker_embedding)
                    logger.info(
                        f"[TTS_CHECK] Câu dài bất thường ({part_wav.size / _MODEL_SR:.2f}s > {limit_s:.2f}s), "
                        f"đọc lại được {wav2.size / _MODEL_SR:.2f}s"
                    )
                    if 0.12 * len(clause_txt.split()) * _MODEL_SR < wav2.size < part_wav.size:
                        part_raw, part_wav = raw2, wav2
                raw_total_samples += int(part_raw.size)
                if part_wav.size:
                    wav_parts.append(part_wav)
                    gap_ms = pause_ms_after - KEEP_LEAD_MS - KEEP_TRAIL_MS
                    if gap_ms > 0 and idx < len(clauses) - 1:
                        wav_parts.append(np.zeros(int(round(_MODEL_SR * gap_ms / 1000.0)), dtype=np.float32))
            wav_arr = np.concatenate(wav_parts, axis=0) if wav_parts else np.zeros(0, dtype=np.float32)

        if wav_arr.size:
            wav_arr = np.pad(wav_arr, (int(_MODEL_SR * PAD_LEAD_MS / 1000), int(_MODEL_SR * PAD_TRAIL_MS / 1000)))
        if wav_arr.size == 0:
            raise RuntimeError("viXTTS trả về mảng âm thanh rỗng (0 mẫu).")
        raw_wav_s = raw_total_samples / float(_MODEL_SR) if _MODEL_SR else 0.0
        trimmed_wav_s = len(wav_arr) / float(_MODEL_SR) if _MODEL_SR else 0.0
        rms_val = float(np.sqrt(np.mean(wav_arr ** 2)))
        rms_db = 20.0 * float(np.log10(max(rms_val, 1e-6)))
        if rms_val < 1e-4:
            logger.warning(f"[TTS_CHECK] Cảnh báo audio đầu ra viXTTS quá nhỏ / im lặng (rms={rms_val:.6f})!")
        wav_bytes = _wav_float_to_bytes(wav_arr, sample_rate=_MODEL_SR, target_peak=0.90)
        if len(wav_bytes) <= 256 or not wav_bytes.startswith(b"RIFF"):
            raise RuntimeError(f"viXTTS trả về header WAV không hợp lệ ({len(wav_bytes)} bytes).")

        dt = time.perf_counter() - t0
        _LAST_TTS_METRICS.clear()
        _LAST_TTS_METRICS.update({
            "raw_s": round(raw_wav_s, 3),
            "trimmed_s": round(trimmed_wav_s, 3),
            "rms": round(rms_val, 4),
            "rms_db": round(rms_db, 1),
            "render_s": round(dt, 2),
            "clauses": len(clauses),
            "sample_rate": _MODEL_SR,
        })
        logger.info(
            f"[TTS_CHECK] raw_wav_s={raw_wav_s:.3f}s trimmed_wav_s={trimmed_wav_s:.3f}s "
            f"sample_rate={_MODEL_SR}Hz rms={rms_val:.4f} rms_db={rms_db:.1f}dB "
            f"clauses={len(clauses)} render_time_s={dt:.2f}s ref={os.path.basename(wav_path)}"
        )
        return wav_bytes
    except Exception:
        try:
            traceback.print_exc()
        except Exception:
            pass
        logger.error(f"[LocalViXTTS] Lỗi synthesize_wav_bytes:\n{traceback.format_exc()}")
        raise
