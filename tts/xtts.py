import os
from typing import Optional
import aiohttp


class XTTSTTS:
    """Kết nối server Coqui XTTS cục bộ (mặc định http://127.0.0.1:8020)."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        speaker_wav: str = "",
        language: str = "vi",
    ):
        self.server_url = (server_url or os.getenv("XTTS_URL", "http://127.0.0.1:8020")).rstrip("/")
        self.speaker_wav = speaker_wav
        self.language = language

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        payload = {
            "text": text,
            "speaker_wav": voice or self.speaker_wav,
            "language": self.language,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.server_url}/tts_to_audio/", json=payload, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"XTTSTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()
