import os
from typing import Optional
import aiohttp


class QwenTTS:
    """Chuyển văn bản thành giọng nói qua DashScope Qwen TTS API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "qwen-tts",
        voice: str = "Cherry",
        endpoint: str = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        self.model = model
        self.voice = voice
        self.endpoint = endpoint

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        if not self.api_key:
            raise RuntimeError("Thiếu biến môi trường DASHSCOPE_API_KEY.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "input": {"text": text, "voice": voice or self.voice},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(self.endpoint, json=payload, headers=headers, timeout=60) as resp:
                data = await resp.json()
                audio_url = data.get("output", {}).get("audio", {}).get("url")
                if resp.status != 200 or not audio_url:
                    raise RuntimeError(f"QwenTTS lỗi: {data}")
                async with session.get(audio_url, timeout=60) as audio_resp:
                    return await audio_resp.read()
