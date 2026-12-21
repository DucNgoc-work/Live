import os
from typing import Optional
import aiohttp


class AzureTTS:
    """Chuyển văn bản thành giọng nói qua Azure Cognitive Services Speech REST API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        region: Optional[str] = None,
        voice: str = "vi-VN-HoaiMyNeural",
        output_format: str = "riff-16khz-16bit-mono-pcm",
    ):
        self.api_key = api_key or os.getenv("AZURE_SPEECH_KEY", "")
        self.region = region or os.getenv("AZURE_SPEECH_REGION", "eastasia")
        self.voice = voice
        self.output_format = output_format

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        if not self.api_key:
            raise RuntimeError("Thiếu biến môi trường AZURE_SPEECH_KEY.")
        target_voice = voice or self.voice
        lang = "-".join(target_voice.split("-")[:2]) if "-" in target_voice else "vi-VN"
        url = f"https://{self.region}.tts.speech.microsoft.com/cognitiveservices/v1"
        ssml = (
            f"<speak version='1.0' xml:lang='{lang}'>"
            f"<voice name='{target_voice}'>{text}</voice></speak>"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self.api_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": self.output_format,
            "User-Agent": "LiveTalking",
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(url, data=ssml.encode("utf-8"), headers=headers, timeout=30) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"AzureTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()
