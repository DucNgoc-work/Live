"""Tách văn bản thành câu ngắn cho TTS. Dùng chung cho /human và viXTTS để hai nơi không lệch nhau."""
from __future__ import annotations

import re
import unicodedata

from auto_tts_lang import detect_lang

SOFT_WORDS = 30  # câu dài hơn mức này mới tách nhẹ ở dấu phẩy
# Tổng khoảng lặng giữa hai mảnh (đã tính phần đuôi/đầu giữ lại sau khi cắt lặng)
PAUSE_SENTENCE_MS = 350
PAUSE_SOFT_MS = 200

_MIN_PART = 8  # mỗi vế sau khi tách phải có ít nhất chừng này từ
_MAX_WORDS = 48  # viXTTS đọc hụt khi một lượt dài quá khoảng 250 ký tự
# Vế có một trong các từ này mới coi là trọn ý (có chủ ngữ và vị ngữ); "sum vầy bên gia đình..." thì không
_CLAUSE = {"là", "đã", "đang", "sẽ", "vẫn", "được", "bị", "không", "chưa", "phải", "cần", "nên", "muốn", "có", "trở", "bắt", "hãy"}


def _is_clause(part: str) -> bool:
    words = [re.sub(r"[^\w]", "", w).lower() for w in part.split()]
    # Vị ngữ phải đứng sau chủ ngữ nên bỏ qua từ mở đầu
    return len(words) >= _MIN_PART and any(w in _CLAUSE for w in words[1:8])


def _split_long(sentence: str, soft_words: int) -> list[str]:
    """Chỉ tách ở dấu phẩy nằm giữa hai vế trọn ý. Không có chỗ như vậy thì để nguyên câu, trừ khi dài quá sức đọc của viXTTS."""
    total = len(sentence.split())
    if total <= soft_words:
        return [sentence]
    cuts = []
    for m in re.finditer(r"[,，、]\s+", sentence):
        left, right = sentence[: m.start() + 1], sentence[m.end() :]
        size = len(left.split())
        if min(size, total - size) < _MIN_PART:
            continue
        good = _is_clause(left) and _is_clause(right)
        if good or total > _MAX_WORDS:
            cuts.append((not good, abs(size - total / 2), left, right))
    if not cuts:
        return [sentence]
    _, _, left, right = min(cuts, key=lambda c: c[:2])
    return _split_long(left, soft_words) + _split_long(right, soft_words)


def ensure_terminal_punct(text: str) -> str:
    """Mọi mảnh đưa vào TTS đều kết thúc bằng dấu câu, nếu không GPT của viXTTS hay sinh vài giây im lặng ở cuối."""
    s = str(text or "").strip().rstrip(",;:，；：、 ")
    if s and s[-1] not in ".?!…。？！":
        s += "."
    return s


_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
_SCALES = ("", " nghìn", " triệu", " tỷ")
# Đơn vị viết tắt, chỉ đổi khi đứng ngay sau con số
_UNITS = {
    "km/h": "ki lô mét trên giờ", "m/s": "mét trên giây", "km": "ki lô mét", "cm": "xăng ti mét", "mm": "mi li mét", "m": "mét", "m2": "mét vuông",
    "m²": "mét vuông", "kg": "ki lô gam", "mg": "mi li gam", "g": "gam", "ml": "mi li lít", "l": "lít", "°c": "độ xê", "°": "độ", "k": "nghìn", "tr": "triệu",
    "đ": "đồng", "₫": "đồng", "vnd": "đồng", "vnđ": "đồng", "$": "đô la", "usd": "đô la", "x": "lần", "%": "phần trăm", "h": "giờ", "p": "phút", "s": "giây",
}
_NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?:,\d{3}){2,}|\d+(?:[.,]\d+)?"
_UNIT_RE = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))


def _read_triple(n: int, full: bool) -> str:
    """Đọc 0-999. full: có nhóm đứng trước nên phải đọc cả "không trăm"."""
    h, t, u = n // 100, n // 10 % 10, n % 10
    out = [f"{_DIGITS[h]} trăm"] if h or full else []
    if t > 1:
        out.append(f"{_DIGITS[t]} mươi")
    elif t == 1:
        out.append("mười")
    elif u and out:
        out.append("lẻ")
    if u:
        out.append("mốt" if u == 1 and t > 1 else "lăm" if u == 5 and t else _DIGITS[u])
    return " ".join(out)


def read_int(n: int) -> str:
    if n == 0:
        return _DIGITS[0]
    if n >= 10**12:
        return " ".join(_DIGITS[int(c)] for c in str(n))
    groups = []
    while n:
        n, r = divmod(n, 1000)
        groups.append(r)
    top = len(groups) - 1
    return " ".join(_read_triple(g, i < top) + _SCALES[i] for i, g in reversed(list(enumerate(groups))) if g)


def _read_number(tok: str) -> str:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", tok):
        tok = tok.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", tok):
        tok = tok.replace(",", "")
    whole, _, frac = tok.replace(",", ".").partition(".")
    if len(whole) > 1 and whole[0] == "0":  # số điện thoại, mã số: đọc từng chữ số
        out = " ".join(_DIGITS[int(c)] for c in whole)
    else:
        out = read_int(int(whole))
    if frac:
        out += " phẩy " + (" ".join(_DIGITS[int(c)] for c in frac) if frac[0] == "0" or len(frac) > 2 else read_int(int(frac)))
    return out


def read_numbers_vi(s: str) -> str:
    """Đổi số, đơn vị và ký hiệu thông dụng sang chữ tiếng Việt, vì viXTTS hay đọc sai hoặc nuốt chữ số."""
    n = lambda v: read_int(int(v))
    s = re.sub(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])", lambda m: f"{n(m[1])} tháng {n(m[2])} năm {n(m[3])}", s)
    s = re.sub(r"(?i)\b(ngày|hôm|mùng|đến|từ)\s+(\d{1,2})/(\d{1,2})(?![\d/])", lambda m: f"{m[1]} {n(m[2])} tháng {n(m[3])}", s)
    s = re.sub(r"(?<![\d/])(\d+)/(\d+)(?![\d/])", lambda m: f"{n(m[1])} trên {n(m[2])}", s)
    s = re.sub(r"(?<!\d)(\d{1,2})(?:[hH]|:)([0-5]\d)(?!\d)", lambda m: f"{n(m[1])} giờ" + (f" {n(m[2])}" if int(m[2]) else ""), s)
    s = re.sub(r"(?<!\d)0\d{2,3}(?:[ .]\d{3}){2}(?!\d)", lambda m: re.sub(r"\D", "", m[0]), s)  # 0912 345 678
    s = re.sub(r"(?<=\d)\s*[xX×]\s*(?=\d)", " nhân ", s)
    s = re.sub(r"\$\s*(" + _NUM + ")", r"\1 $", s)
    s = re.sub(rf"(?i)(?<=\d)(\s*(?:{_UNIT_RE})?)\s*[-–—]\s*(?=\d)", lambda m: f"{m[1]} đến ", s)
    s = re.sub(r"(?<=[^\W\d_])-?(?=\d)", " ", s)  # SPF50, Q10, COVID-19
    s = re.sub(r"(?<![\w])-(?=\d)", "âm ", s)
    s = re.sub(rf"(?i)({_NUM})(?:\s*({_UNIT_RE})(?![^\W_]))?", lambda m: f" {_read_number(m[1])} " + (f"{_UNITS[m[2].lower()]} " if m[2] else ""), s)
    for sym, word in (("%", "phần trăm"), ("&", "và"), ("+", "cộng"), ("=", "bằng")):
        s = s.replace(sym, f" {word} ")
    return s


def _drop_symbols(s: str) -> str:
    """Bỏ emoji và ký hiệu hình; giữ chữ, dấu thanh, số và dấu câu."""
    return "".join(c for c in s if unicodedata.category(c) not in ("So", "Sk", "Cs", "Co", "Cf") and not "\ufe00" <= c <= "\ufe0f" and c != "\u20e3")


def normalize_tts_text(text: str) -> str:
    """
    Làm sạch trước khi tách câu, để giọng đọc và phụ đề dùng đúng một chuỗi:
    bỏ ký tự markdown và emoji, a/b -> "a, b", gạch dài -> ", ", gộp dấu câu lặp; tiếng Việt thì đổi số và đơn vị sang chữ.
    """
    s = unicodedata.normalize("NFC", str(text or "")).replace("\r", "")
    vietnamese = detect_lang(s) == "vi"
    s = re.sub(r"(?m)^\s*[-+•]\s+", "", s)  # gạch đầu dòng
    s = re.sub(r"(?<=\w)_(?=\w)", " ", s)
    s = re.sub(r"[*_`#~]+", "", s)
    s = re.sub(r"(?<=\d)\s*[—–]\s*(?=\d)", "-", s)  # khoảng số 5–10
    if vietnamese:
        s = read_numbers_vi(s)
    s = _drop_symbols(s)
    s = re.sub(r"\s*[—–]+\s*", ", ", s)
    s = re.sub(r"\b(?!(?:km/h|m/s)\b)([^\W\d_]\w*)\s*/\s*(?=\w)|(\w)\s*/\s*(?=[^\W\d_])(?!h\b|s\b)", lambda m: f"{m[1] or m[2]}, ", s)
    s = re.sub(r"(?<=[^\s.?!;:,…])[ \t]*\n+\s*", ". ", s)  # xuống dòng không có dấu câu
    s = re.sub(r'["\u201c\u201d]', "", s)
    s = re.sub(r"\.{2,}|…+", ".", s)
    s = re.sub(r"([!?])[!?.]+", r"\1", s)
    s = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*([.!?])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip(" ,")


def split_sentences(text: str, soft_words: int = SOFT_WORDS) -> list[tuple[str, bool]]:
    """
    Trả về [(mảnh, mảnh này là phần cuối của một câu lớn)]:
    - Chỉ tách ở cuối câu thật: . ? ! ; : … xuống dòng và dấu câu tiếng Trung.
    - Câu dài hơn soft_words từ mới tách nhẹ ở dấu phẩy giữa hai vế trọn ý. Các vế đó đọc liền, không thêm khoảng nghỉ.
    """
    cleaned = normalize_tts_text(text)
    out: list[tuple[str, bool]] = []
    for sent in re.split(r"(?<=[.?!;:…])\s+|(?<=[。？！；：])\s*", cleaned):
        if not re.search(r"\w", sent or ""):
            continue
        parts = _split_long(sent.strip(), soft_words)
        parts = [p[:1].upper() + p[1:] for p in parts]  # mỗi mảnh là một dòng phụ đề riêng nên luôn viết hoa chữ đầu
        out.extend((ensure_terminal_punct(p), k == len(parts) - 1) for k, p in enumerate(parts))
    return out


def split_text(text: str, soft_words: int = SOFT_WORDS) -> list[tuple[str, int]]:
    """Như split_sentences nhưng trả về khoảng nghỉ sau mỗi mảnh (ms), mảnh cuối nghỉ 0."""
    parts = split_sentences(text, soft_words)
    return [(p, 0 if i == len(parts) - 1 else PAUSE_SENTENCE_MS if last else PAUSE_SOFT_MS) for i, (p, last) in enumerate(parts)]
