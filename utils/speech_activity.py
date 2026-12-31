"""Phát hiện khoảng lặng dùng chung cho Wav2Lip, Ultralight và MuseTalk."""
import numpy as np


def speech_mask(
    pcm_16k: np.ndarray,
    n_frames: int,
    fps: int = 25,
    threshold_db: float = -42.0,
    min_silence_ms: float = 200.0,
) -> np.ndarray:
    """True = khung có tiếng nói. Ngưỡng tính theo dBFS, nhưng không thấp hơn đỉnh của câu quá 34 dB
    để câu thu nhỏ hoặc có nhiễu nền vẫn được nhận đúng. Khoảng lặng ngắn (âm bật p/t/k) giữ là tiếng nói."""
    spf = 16000 // fps
    x = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)[: n_frames * spf]
    x = np.pad(x, (0, n_frames * spf - x.size)).reshape(n_frames, spf)
    db = 20.0 * np.log10(np.sqrt((x * x).mean(axis=1)) + 1e-7)
    if n_frames == 0 or db.max() < -60.0:
        return np.zeros(n_frames, dtype=bool)
    limit = max(threshold_db, float(np.percentile(db, 95)) - 34.0)
    limit = min(limit, float(np.percentile(db, 95)) - 15.0)
    speech = db > limit
    # Mở rộng 1 khung hai phía: môi chuẩn bị trước âm và khép sau âm
    speech = speech | np.r_[speech[1:], False] | np.r_[False, speech[:-1]]
    min_run = max(1, int(round(min_silence_ms * fps / 1000.0)))
    k = 0
    while k < n_frames:
        if speech[k]:
            k += 1
            continue
        end = k
        while end < n_frames and not speech[end]:
            end += 1
        if end - k < min_run and k > 0 and end < n_frames:
            speech[k:end] = True
        k = end
    return speech


def blend_envelope(speech: np.ndarray, mouth_closed: np.ndarray, fade_in_frames: int = 4) -> np.ndarray:
    """Độ trộn của ảnh model theo từng khung (1 = miệng từ model, 0 = khung gốc).

    Khi im lặng chỉ trả về khung gốc nếu miệng trong khung gốc đang khép; nếu khung gốc đang há miệng thì
    vẫn dùng model (nó khép miệng khi không có tiếng). Chuyển giữa nghỉ và nói êm bằng cosine ease-in."""
    target = np.where(speech | ~mouth_closed, 1.0, 0.0).astype(np.float32)
    if target.size:
        padded = np.pad(target, 2, mode="edge")
        soft = np.convolve(padded, np.array([0.08, 0.20, 0.44, 0.20, 0.08], np.float32), mode="valid")
        target = np.where(speech, np.maximum(soft, 0.9), soft).astype(np.float32)
        n_in = max(2, min(8, int(fade_in_frames)))
        ramp = [0.5 * (1.0 - float(np.cos(np.pi * (k + 0.5) / n_in))) for k in range(n_in)]
        for k, r in enumerate(ramp[: target.size]):
            target[k] = min(target[k], r)
    return target
