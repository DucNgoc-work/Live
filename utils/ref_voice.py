"""
Quy ước file giọng mẫu của nhân vật: data/avatars/<id>/ref.wav.
Vẫn đọc được ref_voice.wav (tên cũ) nếu nhân vật chưa có ref.wav hợp lệ.
"""
from __future__ import annotations

import wave
from pathlib import Path

REF_NAME = "ref.wav"
REF_NAMES = (REF_NAME, "ref_voice.wav")
AVATARS_DIR = Path(__file__).resolve().parent.parent / "data" / "avatars"


def check_wav(path: str | Path) -> tuple[bool, str]:
    """Kiểm tra file .wav có thật, không rỗng và đúng PCM trước khi đưa vào TTS/FFmpeg."""
    if not path or not Path(path).is_file():
        return False, f"không tìm thấy file '{path}'"
    size = Path(path).stat().st_size
    if size < 1024:
        return False, f"file '{path}' quá nhỏ ({size} bytes)"
    try:
        with wave.open(str(path), "rb") as wf:
            ch, sr, n = wf.getnchannels(), wf.getframerate(), wf.getnframes()
    except Exception as exc:
        return False, f"file '{path}' lỗi đọc WAV: {exc}"
    if ch <= 0 or not 8000 <= sr <= 96000 or n < sr // 4:
        return False, f"file '{path}' sai thông số WAV (sr={sr}, ch={ch}, frames={n})"
    return True, f"OK ({sr}Hz, {ch}ch, {n / float(sr):.1f}s)"


def find_ref_wav(avatar_id: str) -> str:
    """Đường dẫn tương đối (dấu /) tới giọng mẫu hợp lệ của nhân vật, rỗng nếu không có."""
    aid = Path(str(avatar_id or "").strip()).name
    if not aid:
        return ""
    for name in REF_NAMES:
        if check_wav(AVATARS_DIR / aid / name)[0]:
            return f"data/avatars/{aid}/{name}"
    return ""
