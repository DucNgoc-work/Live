import io
import os
import wave
from pathlib import Path
from typing import Optional
import aiohttp
import numpy as np


class XTTSTTS:
    """Kết nối server Coqui XTTS cục bộ (mặc định http://127.0.0.1:8020)."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        speaker_wav: str = "",
        language: str = "auto",
        sample_rate: int = 24000,
    ):
        self.server_url = (server_url or os.getenv("XTTS_URL", "http://127.0.0.1:8020")).rstrip("/")
        self.speaker_wav = speaker_wav
        self.language = language
        self.sample_rate = sample_rate

    def _resolve_wav(self, voice: str = "") -> str:
        candidate = (voice or self.speaker_wav or "").strip()
        if candidate and Path(candidate).exists():
            return str(Path(candidate).resolve())
        avatar_wav = Path("data/avatars") / candidate / "ref.wav"
        if candidate and avatar_wav.exists():
            return str(avatar_wav.resolve())
        return candidate

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        from auto_tts_lang import detect_lang
        lang = detect_lang(text) if self.language == "auto" else self.language
        payload = {
            "text": text,
            "speaker_wav": self._resolve_wav(voice),
            "language": lang,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.server_url}/tts_to_audio/", json=payload, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"XTTSTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()

    async def synthesize(self, text: str, voice: str = "") -> bytes:
        return await self.synthesize_bytes(text, voice=voice)

    async def synthesize_pcm(self, text: str, voice: str = "") -> np.ndarray:
        raw = await self.synthesize_bytes(text, voice=voice)
        if not raw:
            return np.zeros(0, dtype=np.int16)
        with wave.open(io.BytesIO(raw), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
