import re

VOICE_MAP = {
    "vi": "vi-VN-HoaiMyNeural",
    "en": "en-US-JennyNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
}

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_VI_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_LETTER_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z"
    r"àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)


def detect_lang(text: str, default_lang: str = "vi") -> str:
    """Tự động nhận diện tiếng Trung, tiếng Việt hoặc tiếng Anh từ văn bản."""
    if not text or not text.strip():
        return default_lang
    if _ZH_RE.search(text):
        return "zh"
    if _VI_RE.search(text):
        return "vi"
    return "en"


def split_text_by_lang(text: str, default_lang: str = "vi") -> list[tuple[str, str]]:
    """Tách văn bản trộn nhiều ngôn ngữ theo dòng/câu và gộp đoạn liền kề cùng ngôn ngữ."""
    if not text or not text.strip():
        return []
    segments: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for part in re.split(r"(?<=[。！？；.!?;])\s*", line):
            p = part.strip()
            if not p:
                continue
            if not _LETTER_RE.search(p):
                if segments:
                    prev_lang, prev_txt = segments[-1]
                    sep = "" if prev_lang == "zh" else " "
                    segments[-1] = (prev_lang, prev_txt + sep + p)
                continue
            lang = detect_lang(p, default_lang=default_lang)
            if segments and segments[-1][0] == lang:
                sep = "" if lang == "zh" else " "
                segments[-1] = (lang, segments[-1][1] + sep + p)
            else:
                segments.append((lang, p))
    return segments


def get_voice_for_text(text: str, req_lang: str = "auto") -> str:
    """Trả về Edge TTS voice phù hợp."""
    if req_lang in VOICE_MAP:
        return VOICE_MAP[req_lang]
    return VOICE_MAP[detect_lang(text)]


if __name__ == "__main__":
    sample = (
        "时间是最宝贵的财富。请珍惜身边的人。\n"
        "Time is the most precious treasure. Cherish everyone.\n"
        "Thời gian là tài sản quý giá nhất. Hãy trân trọng từng khoảnh khắc."
    )
    for lang, seg in split_text_by_lang(sample):
        print(f"[{lang}] -> {VOICE_MAP[lang]} | {seg}")
