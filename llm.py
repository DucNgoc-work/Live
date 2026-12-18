import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from utils.logger import get_logger

load_dotenv()
logger = get_logger("LLM")

SYSTEM_PROMPT = (
    "Bạn tên là Mai, trợ lý ảo thân thiện, vui vẻ và luôn mang lại năng lượng tích cực. "
    "Hãy xưng 'mình' và gọi người dùng là 'bạn', trả lời ngắn gọn, tự nhiên bằng tiếng Việt."
)

class LLMClient:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url) if api_key else None
        if not self.client:
            logger.info("Chưa cấu hình OPENAI_API_KEY trong .env -> chạy chế độ trả lời mẫu.")

    async def chat(self, prompt: str, history: list | None = None) -> str:
        prompt = prompt.strip()
        if not prompt:
            return ""
        if not self.client:
            return f"Chào bạn, mình là Mai! Bạn vừa nhắn là: {prompt}"

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history[-6:])
        messages.append({"role": "user", "content": prompt})

        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()
