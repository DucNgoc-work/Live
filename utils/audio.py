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
