import os
from typing import List, Dict
from dotenv import load_dotenv
from utils.logger import get_logger

load_dotenv()
logger = get_logger("LLM")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

SYSTEM_PROMPT = (
    "Bạn là trợ lý ảo Live Talking Avatar của Lê Đức Ngọc. "
    "Hãy trả lời ngắn gọn, tự nhiên bằng tiếng Việt (1-3 câu) để dễ đọc qua giọng nói TTS."
)

_client = None
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        _client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        logger.info(f"Đã bật LLM thật với model: {LLM_MODEL}")
    except Exception as exc:
        logger.warning(f"Không khởi tạo được OpenAI client ({exc}) -> dùng chế độ trả lời mẫu.")
else:
    logger.info("Chưa cấu hình OPENAI_API_KEY trong .env -> chạy chế độ trả lời mẫu.")


def chat_reply(user_text: str, history: List[Dict[str, str]] | None = None) -> str:
    """Sinh câu trả lời cho nhân vật ảo từ văn bản người dùng."""
    text = (user_text or "").strip()
    if not text:
        return "Bạn muốn hỏi tôi điều gì nào?"

    if _client is None:
        return f"Tôi đã nghe bạn nói: {text}. Hiện tôi đang chạy ở chế độ trả lời mẫu vì chưa cấu hình OPENAI_API_KEY trong file .env."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history[-6:])
    messages.append({"role": "user", "content": text})

    try:
        resp = _client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=180,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.error(f"Lỗi gọi LLM API: {exc}")
        return f"Xin lỗi, tôi gặp lỗi khi kết nối AI: {exc}"


class LLMClient:
    """Wrapper tương thích với server/routes.py."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        self.api_key = api_key or OPENAI_API_KEY
        self.base_url = base_url or OPENAI_BASE_URL
        self.model = model or LLM_MODEL

    def chat(self, user_text: str, history: List[Dict[str, str]] | None = None) -> str:
        return chat_reply(user_text, history=history)

    async def achat(self, user_text: str, history: List[Dict[str, str]] | None = None) -> str:
        return chat_reply(user_text, history=history)
