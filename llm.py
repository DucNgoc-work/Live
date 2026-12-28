import os
from config import CONFIG
from utils.logger import get_logger

logger = get_logger("LLM")


def _is_valid_api_key(key: str) -> bool:
    k = (key or "").strip()
    if not k or len(k) < 16:
        return False
    low = k.lower()
    if "your-" in low or "example" in low or "placeholder" in low or "xxxx" in low:
        return False
    return True


class LLMClient:
    """Client chat LLM hỗ trợ kịch bản bán hàng Livestream AI (có dự phòng khi chưa điền OPENAI_API_KEY thật)."""

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        self.has_valid_key = _is_valid_api_key(self.api_key)
        self.default_system_prompt = (
            CONFIG.get("llm", {}).get("system_prompt")
            or "Bạn là MC Livestream bán hàng AI thân thiện, trả lời ngắn gọn 1-2 câu tự nhiên bằng tiếng Việt, kêu gọi khách bấm vào giỏ hàng."
        )
        if not self.has_valid_key:
            logger.info("Chưa cấu hình OPENAI_API_KEY hợp lệ trong .env -> dùng bộ trả lời bán hàng FAQ nội bộ.")

    async def chat(self, prompt: str, system_prompt: str = "") -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        sys_msg = (system_prompt or "").strip() or self.default_system_prompt
        if not self.has_valid_key:
            return f"Cảm ơn bạn đã quan tâm! Về câu hỏi '{prompt}', bạn bấm vào giỏ hàng góc dưới để xem ưu đãi giảm giá và freeship ngay hôm nay nhé!"
        try:
            from openai import AsyncOpenAI  # type: ignore

            client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            resp = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=160,
            )
            content = resp.choices[0].message.content or ""
            return content.strip() or f"Cảm ơn bạn đã bình luận: {prompt}"
        except Exception as exc:
            logger.warning(f"LLM gọi API lỗi, fallback mẫu: {exc}")
            return "Cảm ơn bạn đã quan tâm! Bạn kiểm tra giỏ hàng để nhận mã giảm giá freeship ngay hôm nay nhé!"
