import os
from typing import Optional
import aiohttp


class SoVITSTTS:
    """Kết nối server GPT-SoVITS cục bộ (mặc định http://127.0.0.1:9880)."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        ref_audio_path: str = "",
        prompt_text: str = "",
        prompt_lang: str = "vi",
        text_lang: str = "vi",
    ):
        self.server_url = (server_url or os.getenv("SOVITS_URL", "http://127.0.0.1:9880")).rstrip("/")
        self.ref_audio_path = ref_audio_path
        self.prompt_text = prompt_text
        self.prompt_lang = prompt_lang
        self.text_lang = text_lang

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        payload = {
            "text": text,
            "text_lang": self.text_lang,
            "ref_audio_path": voice or self.ref_audio_path,
            "prompt_text": self.prompt_text,
            "prompt_lang": self.prompt_lang,
            "media_type": "wav",
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.server_url}/tts", json=payload, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"SoVITSTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()
