import asyncio
import os
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import aiohttp
import numpy as np

from registry import TTS_REGISTRY
from utils.audio import decode_bytes_to_pcm16


class XTTSTTS:
    """
    Voice Cloning viXTTS:
    - Mặc định chạy trực tiếp IN-PROCESS ngay trong app.py (cổng 8030), không cần server rời.
    - Chỉ gọi HTTP khi người dùng chủ động truyền remote URL (khác localhost/127.0.0.1).
    """

    def __init__(
        self,
        server_url: Optional[str] = None,
        speaker_wav: str = "",
        voice: str = "",
        language: str = "auto",
        sample_rate: int = 24000,
    ):
        self.server_url = (server_url or os.getenv("XTTS_REMOTE_URL", "")).rstrip("/")
        self.speaker_wav = speaker_wav or voice
        self.voice = self.speaker_wav
        self.language = language
        self.sample_rate = sample_rate

    def _resolve_wav(self, voice: str = "") -> str:
        candidate = (voice or self.speaker_wav or "").strip()
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
        for fname in ("ref_voice.wav", "ref.wav"):
            avatar_wav = Path("data/avatars") / candidate / fname
            if candidate and avatar_wav.is_file():
                return str(avatar_wav.resolve())
        return candidate

    def _is_remote_server(self) -> bool:
        if not self.server_url:
            return False
        host = (urlparse(self.server_url).hostname or "").lower()
        return host not in ("", "127.0.0.1", "localhost", "::1")

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        from auto_tts_lang import detect_lang

        lang = detect_lang(text) if self.language == "auto" else self.language
        wav_path = self._resolve_wav(voice)

        # Chế độ mặc định: chạy trực tiếp IN-PROCESS trong cổng 8030
        if not self._is_remote_server():
            from tts.local_vixtts import synthesize_wav_bytes

            return await asyncio.to_thread(synthesize_wav_bytes, text, wav_path, lang)

        # Tùy chọn nâng cao: gọi remote GPU server nếu người dùng đặt XTTS_REMOTE_URL
        timeout = aiohttp.ClientTimeout(total=120.0, connect=5.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            if wav_path and Path(wav_path).is_file():
                form = aiohttp.FormData()
                form.add_field("text", text)
                form.add_field("language", lang)
                form.add_field(
                    "speaker_wav",
                    Path(wav_path).read_bytes(),
                    filename=Path(wav_path).name,
                    content_type="audio/wav",
                )
                async with session.post(f"{self.server_url}/tts_clone", data=form) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    if resp.status != 404:
                        raise RuntimeError(f"XTTSTTS (/tts_clone) lỗi HTTP {resp.status}: {await resp.text()}")

            payload = {
                "text": text,
                "speaker_wav": wav_path,
                "language": lang,
            }
            async with session.post(f"{self.server_url}/tts_to_audio/", json=payload) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"XTTSTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()

    async def synthesize(self, text: str, voice: str = "") -> bytes:
        return await self.synthesize_bytes(text, voice=voice)

    async def synthesize_pcm(self, text: str, voice: str = "", target_rate: int = 48000) -> np.ndarray:
        raw = await self.synthesize_bytes(text, voice=voice)
        if not raw:
            return np.zeros(0, dtype=np.int16)
        return decode_bytes_to_pcm16(raw, target_rate=target_rate)


TTS_REGISTRY.register("xtts")(XTTSTTS)
