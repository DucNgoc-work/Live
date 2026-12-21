import base64
import os
import uuid
from typing import Optional
import aiohttp


class DoubaoTTS:
    """Chuyển văn bản thành giọng nói qua Volcano Engine (Doubao) TTS HTTP API."""

    def __init__(
        self,
        appid: Optional[str] = None,
        token: Optional[str] = None,
        cluster: Optional[str] = None,
        voice: str = "BV001_streaming",
        endpoint: str = "https://openspeech.bytedance.com/api/v1/tts",
    ):
        self.appid = appid or os.getenv("DOUBAO_APPID", "")
        self.token = token or os.getenv("DOUBAO_TOKEN", "")
        self.cluster = cluster or os.getenv("DOUBAO_CLUSTER", "volcano_tts")
        self.voice = voice
        self.endpoint = endpoint

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        if not self.appid or not self.token:
            raise RuntimeError("Thiếu DOUBAO_APPID hoặc DOUBAO_TOKEN.")
        payload = {
            "app": {"appid": self.appid, "token": self.token, "cluster": self.cluster},
            "user": {"uid": "livetalking"},
            "audio": {"voice_type": voice or self.voice, "encoding": "wav", "rate": 16000},
            "request": {"reqid": uuid.uuid4().hex, "text": text, "operation": "query"},
        }
        headers = {"Authorization": f"Bearer;{self.token}", "Content-Type": "application/json"}
        async with aiohttp.ClientSession() as session:
            async with session.post(self.endpoint, json=payload, headers=headers, timeout=30) as resp:
                data = await resp.json()
                if resp.status != 200 or "data" not in data:
                    raise RuntimeError(f"DoubaoTTS lỗi: {data}")
                return base64.b64decode(data["data"])
