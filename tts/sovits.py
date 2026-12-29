import os
from pathlib import Path
from typing import Optional

import aiohttp
import numpy as np

from registry import TTS_REGISTRY
from utils.audio import decode_bytes_to_pcm16


class SoVITSTTS:
    """Kết nối server GPT-SoVITS cục bộ hoặc từ xa (SOVITS_URL)."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        ref_audio_path: str = "",
        voice: str = "",
        prompt_text: str = "",
        prompt_lang: str = "vi",
        text_lang: str = "auto",
        sample_rate: int = 24000,
    ):
        self.server_url = (server_url or os.getenv("SOVITS_URL", "http://127.0.0.1:9880")).rstrip("/")
        self.ref_audio_path = ref_audio_path or voice
        self.voice = self.ref_audio_path
        self.prompt_text = prompt_text
        self.prompt_lang = prompt_lang
        self.text_lang = text_lang
        self.sample_rate = sample_rate

    def _resolve_ref(self, voice: str = ""):
        candidate = (voice or self.ref_audio_path or "").strip()
        ref_wav = candidate
        ref_txt = self.prompt_text
        if candidate and Path(candidate).is_file():
            wav_path = Path(candidate).resolve()
            ref_wav = str(wav_path)
            for txt_name in (wav_path.with_suffix(".txt").name, "ref_text.txt", "ref_voice.txt", "ref.txt"):
                txt_path = wav_path.with_name(txt_name)
                if not ref_txt and txt_path.exists():
                    ref_txt = txt_path.read_text(encoding="utf-8").strip()
                    if ref_txt:
                        break
        elif candidate:
            for wav_name in ("ref_voice.wav", "ref.wav"):
                wav_path = Path("data/avatars") / candidate / wav_name
                if wav_path.is_file():
                    ref_wav = str(wav_path.resolve())
                    for txt_name in ("ref_text.txt", "ref_voice.txt", "ref.txt"):
                        txt_path = wav_path.with_name(txt_name)
                        if not ref_txt and txt_path.exists():
                            ref_txt = txt_path.read_text(encoding="utf-8").strip()
                            if ref_txt:
                                break
                    break
        return ref_wav, ref_txt

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        from auto_tts_lang import detect_lang

        lang = detect_lang(text) if self.text_lang == "auto" else self.text_lang
        ref_wav, ref_txt = self._resolve_ref(voice)
        payload = {
            "text": text,
            "text_lang": lang,
            "ref_audio_path": ref_wav,
            "prompt_text": ref_txt,
            "prompt_lang": self.prompt_lang,
            "media_type": "wav",
        }
        timeout = aiohttp.ClientTimeout(total=120, connect=3.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{self.server_url}/tts", json=payload) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"SoVITSTTS lỗi HTTP {resp.status}: {await resp.text()}")
                return await resp.read()

    async def synthesize(self, text: str, voice: str = "") -> bytes:
        return await self.synthesize_bytes(text, voice=voice)

    async def synthesize_pcm(self, text: str, voice: str = "", target_rate: int = 48000) -> np.ndarray:
        raw = await self.synthesize_bytes(text, voice=voice)
        if not raw:
            return np.zeros(0, dtype=np.int16)
        return decode_bytes_to_pcm16(raw, target_rate=target_rate)


TTS_REGISTRY.register("sovits")(SoVITSTTS)
