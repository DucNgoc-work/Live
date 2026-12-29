import os
from typing import Optional
import aiohttp


class OmniTTS:
    """Gọi dịch vụ TTS chuẩn OpenAI-compatible (/v1/audio/speech) nếu người dùng cấu hình OMNI_TTS_URL."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "tts-1",
        voice: str = "alloy",
    ):
        self.base_url = (base_url or os.getenv("OMNI_TTS_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("OMNI_TTS_API_KEY", "")
        self.model = model
        self.voice = voice

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        if not self.base_url:
            raise RuntimeError("Chưa cấu hình OMNI_TTS_URL; mặc định hệ thống dùng viXTTS nội bộ trên cổng 8030.")
        url = f"{self.base_url}/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "input": text,
            "voice": voice or self.voice,
            "response_format": "wav",
        }
        timeout = aiohttp.ClientTimeout(total=30.0, connect=2.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"OmniTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()
