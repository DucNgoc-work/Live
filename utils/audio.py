import os
import wave
import numpy as np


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
    """Lưu mảng float32 [-1, 1] thành file WAV PCM 16-bit mono."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Chuẩn hóa biên độ âm thanh tránh rè hoặc quá nhỏ."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    return audio * (target_peak / peak)


def decode_audio_to_pcm(data: bytes | str, sample_rate: int = 16000) -> np.ndarray:
    """Chuyển dữ liệu âm thanh (đường dẫn file WAV/MP3 hoặc bytes PCM) sang mảng float32 mono."""
    if isinstance(data, str):
        if os.path.exists(data) and data.lower().endswith(".wav"):
            audio, _ = load_wav_pcm16(data)
            return audio
        try:
            import subprocess
            cmd = [
                "ffmpeg", "-v", "error", "-i", data,
                "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"
            ]
            raw = subprocess.check_output(cmd)
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            return np.zeros(0, dtype=np.float32)

    if not data:
        return np.zeros(0, dtype=np.float32)

    try:
        import subprocess
        cmd = [
            "ffmpeg", "-v", "error", "-i", "pipe:0",
            "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"
        ]
        proc = subprocess.run(cmd, input=data, capture_output=True, check=True)
        return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        trimmed = data[: len(data) - (len(data) % 2)]
        return np.frombuffer(trimmed, dtype=np.int16).astype(np.float32) / 32768.0
