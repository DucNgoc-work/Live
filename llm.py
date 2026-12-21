import os
from utils.logger import get_logger

logger = get_logger("LLM")


class LLMClient:
    """Client chat LLM có chế độ trả lời mẫu khi chưa cấu hình OPENAI_API_KEY."""

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        if not self.api_key:
            logger.info("Chưa cấu hình OPENAI_API_KEY trong .env -> chạy chế độ trả lời mẫu.")

    async def chat(self, prompt: str) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        if not self.api_key:
            return f"Đã nhận: {prompt}"
        try:
            from openai import AsyncOpenAI  # type: ignore
            client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            resp = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Trả lời ngắn gọn, tự nhiên bằng tiếng Việt."},
                    {"role": "user", "content": prompt},
                ],
            )
            content = resp.choices[0].message.content or ""
            return content.strip() or f"Đã nhận: {prompt}"
        except Exception as exc:
            logger.warning(f"LLM gọi API lỗi, fallback mẫu: {exc}")
            return f"Đã nhận: {prompt}"
