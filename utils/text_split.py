"""Tách văn bản thành câu ngắn cho TTS. Dùng chung cho /human và viXTTS để hai nơi không lệch nhau."""
from __future__ import annotations

import re

SOFT_WORDS = 16
# Tổng khoảng lặng giữa hai mảnh (đã tính phần đuôi/đầu giữ lại sau khi cắt lặng)
PAUSE_SENTENCE_MS = 350
PAUSE_SOFT_MS = 200

_CONJ = {"nhưng", "vì", "nên", "để", "khi", "rồi", "như", "cùng", "và", "hoặc", "hay"}
# Các cặp từ đi liền, không được tách trước từ thứ hai
_KEEP_WITH_PREV = {
    "như": {"dường", "gần", "giống", "hình", "cũng", "hầu", "ví", "coi", "xem"},
    "cùng": {"cuối", "vô", "sau"},
    "nên": {"trở", "làm", "tạo", "dựng"},
    "khi": {"đôi", "mỗi", "có", "lắm", "ít"},
    "hay": {"rất", "thật", "khá", "càng", "cực"},
    "để": {"có", "đủ", "đã"},
    "rồi": {"xong", "đã"},
}
# Từ đứng trước mà tách thì phải kéo theo sang mảnh sau: "trong khi", "bởi vì", "cho nên"...
_PULL_PREV = {"khi": {"trong", "sau", "trước", "đến", "từ"}, "vì": {"bởi", "tại"}, "nên": {"cho"}, "cùng": {"và"}}
# Từ nối yếu, chỉ dùng khi không có chỗ ngắt nào tốt hơn ở gần
_WEAK = {"như", "cùng", "hay"}
_MIN_PART = 4


def _word(tok: str) -> str:
    return re.sub(r"[^\w]", "", tok).lower()


def _split_conj(part: str, soft_words: int) -> list[str]:
    words = part.split()
    if len(words) <= soft_words:
        return [part]
    best, best_dist = -1, 10**9
    for i in range(_MIN_PART, len(words) - _MIN_PART + 1):
        cur, prev = _word(words[i]), _word(words[i - 1])
        if cur not in _CONJ or prev in _KEEP_WITH_PREV.get(cur, ()):
            continue
        if cur == "cùng" and i + 1 < len(words) and _word(words[i + 1]) == "nhau":
            continue
        cut = i - 1 if prev in _PULL_PREV.get(cur, ()) else i
        if cut < _MIN_PART:
            continue
        dist = abs(cut - len(words) / 2) + (6 if cur in _WEAK else 0)
        if dist < best_dist:
            best, best_dist = cut, dist
    if best < 0:
        return [part]  # Không có chỗ ngắt tự nhiên thì để nguyên, không cắt cứng giữa cụm từ
    return _split_conj(" ".join(words[:best]), soft_words) + _split_conj(" ".join(words[best:]), soft_words)


def _split_long(sentence: str, soft_words: int) -> list[str]:
    if len(sentence.split()) <= soft_words:
        return [sentence]
    out: list[str] = []
    buf = ""
    for seg in re.split(r"(?<=[,，、])\s+", sentence):
        cand = f"{buf} {seg}".strip()
        if buf and len(cand.split()) > soft_words:
            out.append(buf)
            buf = seg
        else:
            buf = cand
    if buf:
        # Mẩu cuối quá ngắn thì gộp lại với mảnh trước cho giọng liền mạch
        if out and len(buf.split()) < _MIN_PART:
            out[-1] = f"{out[-1]} {buf}"
        else:
            out.append(buf)
    return [p for part in out for p in _split_conj(part, soft_words)]


def ensure_terminal_punct(text: str) -> str:
    """Mọi mảnh đưa vào TTS đều kết thúc bằng dấu câu, nếu không GPT của viXTTS hay sinh vài giây im lặng ở cuối."""
    s = str(text or "").strip().rstrip(",;:，；：、 ")
    if s and s[-1] not in ".?!…。？！":
        s += "."
    return s


def split_text(text: str, soft_words: int = SOFT_WORDS) -> list[tuple[str, int]]:
    """
    Trả về [(mảnh, khoảng nghỉ sau mảnh tính bằng ms)], mảnh cuối nghỉ 0:
    - Tách câu theo . ? ! ; : … và dấu câu tiếng Trung.
    - Câu dài hơn soft_words từ thì tách mềm theo dấu phẩy, sau đó theo từ nối.
    """
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    cleaned = re.sub(r'["\u201c\u201d]', "", cleaned)
    out: list[tuple[str, int]] = []
    for sent in re.split(r"(?<=[.?!;:…])\s+|(?<=[。？！；：])\s*", cleaned):
        if not re.search(r"\w", sent or ""):
            continue
        parts = _split_long(sent.strip(), soft_words)
        for k, p in enumerate(parts):
            out.append((ensure_terminal_punct(p), PAUSE_SENTENCE_MS if k == len(parts) - 1 else PAUSE_SOFT_MS))
    if out:
        out[-1] = (out[-1][0], 0)
    return out
