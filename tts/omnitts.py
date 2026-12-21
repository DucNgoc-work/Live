import os
from typing import Optional
import aiohttp


class OmniTTS:
    """Gọi dịch vụ TTS chuẩn OpenAI-compatible (/v1/audio/speech)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "tts-1",
        voice: str = "alloy",
    ):
        self.base_url = (base_url or os.getenv("OMNI_TTS_URL", "http://127.0.0.1:8880/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OMNI_TTS_API_KEY", "")
        self.model = model
        self.voice = voice

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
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
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"OmniTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()
