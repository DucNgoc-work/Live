import io
import os
import wave
import numpy as np

# Khoảng lặng giữ lại ở hai đầu mỗi câu, dùng chung cho mọi giọng
EDGE_LEAD_MS, EDGE_TAIL_MS, EDGE_FADE_MS = 40, 90, 12


def load_wav_pcm16(path: str) -> tuple[np.ndarray, int]:
    """Đọc file WAV PCM 16-bit và trả về mảng float32 trong khoảng [-1, 1]."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file âm thanh: {path}")
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, sample_rate


def save_wav_pcm16(path: str, audio: np.ndarray, sample_rate: int = 16000):
    """Lưu mảng float32 [-1, 1] hoặc int16 thành file WAV PCM 16-bit mono."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arr = np.asarray(audio).reshape(-1)
    if arr.dtype == np.int16:
        pcm16 = arr
    else:
        clipped = np.clip(arr.astype(np.float32), -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def pcm16_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 48000) -> bytes:
    """Đóng gói mảng int16 mono thành bytes chuẩn WAV."""
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Chuẩn hóa biên độ âm thanh tránh rè hoặc quá nhỏ."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    return audio * (target_peak / peak)


def _resample_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate == dst_rate or src_rate <= 0:
        return samples.astype(np.int16, copy=False)
    n_out = max(1, int(round(samples.size * float(dst_rate) / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    out = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(out, -32768.0, 32767.0).astype(np.int16)


def level_speech(wav: np.ndarray, peak: float = 0.92, max_gain: float = 20.0) -> np.ndarray:
    """Đưa đỉnh âm thanh về `peak` trước khi trích mel/HuBERT/Whisper, để giọng nhỏ vẫn cho khẩu hình rõ. Không khuếch đại tiếng nền."""
    wav = np.asarray(wav, dtype=np.float32)
    top = float(np.max(np.abs(wav))) if wav.size else 0.0
    return wav if top < 1e-3 else np.clip(wav * min(peak / top, max_gain), -1.0, 1.0)


def to_float16k(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    """PCM int16 (hoặc float) ở sample_rate bất kỳ -> float32 mono 16 kHz trong [-1, 1], dùng cho mel/HuBERT."""
    raw = np.asarray(pcm).reshape(-1)
    wav = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer) or (wav.size and float(np.max(np.abs(wav))) > 1.5):
        wav = wav / 32768.0
    if wav.size and int(sample_rate) != 16000:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(16000, int(sample_rate))
        wav = resample_poly(wav, 16000 // g, int(sample_rate) // g).astype(np.float32, copy=False)
    return np.clip(wav, -1.0, 1.0)


def trim_edge_silence(
    pcm: np.ndarray,
    sample_rate: int = 48000,
    threshold: int = 180,
    keep_lead_ms: int = EDGE_LEAD_MS,
    keep_tail_ms: int = EDGE_TAIL_MS,
) -> np.ndarray:
    """
    Cắt khoảng lặng chết ở đầu/cuối luồng MP3 từ Edge TTS (encoder delay ~30-80ms đầu
    và padding cuối) nhưng giữ lại một khoảng đệm ngắn tự nhiên để miệng mở ngay khi có tiếng
    và khép gọn ngay khi dứt câu.
    """
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return arr
    active = np.flatnonzero(np.abs(arr) >= int(threshold))
    if active.size == 0:
        return arr
    lead_samples = max(0, int(round(sample_rate * keep_lead_ms / 1000.0)))
    tail_samples = max(0, int(round(sample_rate * keep_tail_ms / 1000.0)))
    start = max(0, int(active[0]) - lead_samples)
    end = min(arr.size, int(active[-1]) + 1 + tail_samples)
    out = arr[start:end].astype(np.float32)
    fade = min(out.size // 4, int(round(sample_rate * EDGE_FADE_MS / 1000.0)))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return (normalize_audio(out, 0.90) * 32767.0).astype(np.int16)


def decode_bytes_to_pcm16(
    data: bytes,
    target_rate: int = 48000,
    trim_silence: bool = False,
) -> np.ndarray:
    """Giải mã mọi định dạng âm thanh/video (wav, mp3, m4a, ogg, mp4...) sang PCM int16 mono ở target_rate."""
    if not data:
        return np.zeros(0, dtype=np.int16)

    pcm = np.zeros(0, dtype=np.int16)

    # 1. Ưu tiên PyAV (đã cài sẵn cùng aiortc, hỗ trợ đa định dạng không cần ffmpeg.exe)
    try:
        import av  # type: ignore

        container = av.open(io.BytesIO(data))
        if container.streams.audio:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=int(target_rate))
            chunks = []
            for frame in container.decode(audio=0):
                for rframe in resampler.resample(frame):
                    chunks.append(rframe.to_ndarray().reshape(-1).astype(np.int16))
            for rframe in resampler.resample(None):
                chunks.append(rframe.to_ndarray().reshape(-1).astype(np.int16))
            container.close()
            if chunks:
                pcm = np.concatenate(chunks)
        else:
            container.close()
    except Exception:
        pass

    # 2. Dự phòng WAV chuẩn
    if pcm.size == 0:
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                src_rate = wf.getframerate()
                n_channels = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
            arr = np.frombuffer(raw, dtype=np.int16)
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels).mean(axis=1).astype(np.int16)
            pcm = _resample_int16(arr, src_rate, target_rate)
        except Exception:
            pass

    # 3. Dự phòng cuối: FFmpeg CLI
    if pcm.size == 0:
        try:
            import subprocess

            cmd = [
                "ffmpeg", "-v", "error", "-i", "pipe:0",
                "-f", "s16le", "-ac", "1", "-ar", str(int(target_rate)), "-"
            ]
            proc = subprocess.run(cmd, input=data, capture_output=True, check=True)
            pcm = np.frombuffer(proc.stdout, dtype=np.int16).copy()
        except Exception:
            return np.zeros(0, dtype=np.int16)

    if trim_silence and pcm.size > 0:
        pcm = trim_edge_silence(pcm, sample_rate=int(target_rate))
    return pcm


def extract_ref_wav_from_video(
    video_path: str,
    out_wav_path: str,
    sample_rate: int = 24000,
    max_sec: float = 10.0,
) -> bool:
    """Tách đoạn âm thanh gốc (tối đa max_sec giây) từ video source.mp4 thành ref.wav chuẩn mono."""
    if not video_path or not os.path.isfile(video_path):
        return False

    try:
        import av  # type: ignore

        container = av.open(video_path)
        if not container.streams.audio:
            container.close()
            return False

        resampler = av.AudioResampler(format="s16", layout="mono", rate=int(sample_rate))
        max_samples = int(sample_rate * max_sec) if max_sec and max_sec > 0 else 0
        chunks = []
        total = 0

        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray().reshape(-1).astype(np.int16)
                chunks.append(arr)
                total += arr.size
                if max_samples and total >= max_samples:
                    break
            if max_samples and total >= max_samples:
                break

        container.close()
        if not chunks:
            return False

        pcm = np.concatenate(chunks)
        if max_samples and pcm.size > max_samples:
            pcm = pcm[:max_samples]
        if pcm.size < int(sample_rate * 0.2):
            return False

        audio_f32 = normalize_audio(pcm.astype(np.float32) / 32768.0, target_peak=0.92)
        tmp_path = out_wav_path + ".tmp.wav"
        save_wav_pcm16(tmp_path, audio_f32, sample_rate=int(sample_rate))
        os.replace(tmp_path, out_wav_path)
        return True
    except Exception:
        tmp_path = out_wav_path + ".tmp.wav"
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return False


def decode_audio_to_pcm(data: bytes | str, sample_rate: int = 16000) -> np.ndarray:
    """Chuyển dữ liệu âm thanh (đường dẫn file WAV/MP3 hoặc bytes) sang mảng float32 mono."""
    if isinstance(data, str):
        if not os.path.isfile(data):
            return np.zeros(0, dtype=np.float32)
        with open(data, "rb") as f:
            raw_bytes = f.read()
        return decode_bytes_to_pcm16(raw_bytes, target_rate=sample_rate).astype(np.float32) / 32768.0

    if not data:
        return np.zeros(0, dtype=np.float32)
    return decode_bytes_to_pcm16(data, target_rate=sample_rate).astype(np.float32) / 32768.0
