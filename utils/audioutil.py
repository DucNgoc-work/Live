import numpy as np


def split_audio_chunks(audio: np.ndarray, chunk_size: int = 3200) -> list[np.ndarray]:
    """Chia mảng âm thanh thành các gói nhỏ (mặc định 200ms ở 16kHz)."""
    if audio.size == 0:
        return []
    chunks = []
    for start in range(0, len(audio), chunk_size):
        chunk = audio[start:start + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        chunks.append(chunk)
    return chunks


def rms_energy(chunk: np.ndarray) -> float:
    """Tính năng lượng RMS để phát hiện đang nói hay im lặng."""
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk))))


def is_speech(chunk: np.ndarray, threshold: float = 0.015) -> bool:
    """Trả về True nếu năng lượng âm thanh vượt ngưỡng giọng nói."""
    return rms_energy(chunk) >= threshold
