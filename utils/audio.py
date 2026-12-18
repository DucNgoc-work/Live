import io
import av
import numpy as np

def decode_audio_to_pcm(audio_bytes: bytes, fmt: str = "mp3", target_rate: int = 48000) -> np.ndarray:
    """Giải mã dữ liệu âm thanh (MP3/WAV) sang mảng PCM int16 mono."""
    container = av.open(io.BytesIO(audio_bytes), format=fmt)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
    chunks = []
    for frame in container.decode(audio=0):
        for rf in resampler.resample(frame):
            chunks.append(rf.to_ndarray().flatten())
    for rf in resampler.resample(None):
        chunks.append(rf.to_ndarray().flatten())
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16)

def pcm_rms_level(pcm_int16: np.ndarray) -> float:
    """Tính biên độ âm thanh chuẩn hóa về khoảng 0.0 -> 1.0."""
    if pcm_int16 is None or len(pcm_int16) == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(pcm_int16.astype(np.float32) ** 2))) / 32768.0
    return min(1.0, rms * 6.0)
