import asyncio
import io
import wave
import numpy as np
from registry import TTS_REGISTRY
from tts.base_tts import BaseTTS
from utils.logger import get_logger

logger = get_logger("EdgeTTS")

try:
    import edge_tts  # type: ignore
    HAS_EDGE_TTS = True
except Exception:
    edge_tts = None
    HAS_EDGE_TTS = False


class EdgeTTS(BaseTTS):
    """Bộ tổng hợp giọng nói Edge TTS có dự phòng PCM yên lặng khi offline."""

    def __init__(self, voice: str = "vi-VN-HoaiMyNeural", sample_rate: int = 48000):
        super().__init__(voice=voice)
        self.sample_rate = sample_rate

    async def synthesize(self, text: str) -> bytes:
        text = (text or "").strip()
        if not text:
            return b""
        if HAS_EDGE_TTS:
            try:
                from auto_tts_lang import split_text_by_lang, VOICE_MAP
                segments = split_text_by_lang(text)
                buf = bytearray()
                for lang, seg in segments:
                    voice = VOICE_MAP.get(lang, self.voice)
                    communicate = edge_tts.Communicate(text=seg, voice=voice)
                    async for chunk in communicate.stream():
                        if chunk.get("type") == "audio":
                            buf.extend(chunk.get("data", b""))
                if buf:
                    return bytes(buf)
            except Exception as exc:
                logger.warning(f"EdgeTTS lỗi mạng/giọng ({self.voice}), dùng dự phòng: {exc}")

        # Dự phòng WAV PCM 16-bit mono ngắn để luồng không bị lỗi
        duration_sec = min(3.0, max(0.4, len(text) * 0.04))
        n_samples = int(self.sample_rate * duration_sec)
        pcm = np.zeros(n_samples, dtype=np.int16)
        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm.tobytes())
        return out.getvalue()

    async def synthesize_pcm(self, text: str, trim_silence: bool = True) -> np.ndarray:
        raw = await self.synthesize(text)
        if not raw:
            return np.zeros(0, dtype=np.int16)
        try:
            from utils.audio import decode_bytes_to_pcm16

            pcm = decode_bytes_to_pcm16(raw, target_rate=self.sample_rate, trim_silence=trim_silence)
            if pcm.size > 0:
                return pcm
        except Exception:
            pass
        try:
            import av  # type: ignore

            container = av.open(io.BytesIO(raw))
            resampler = av.AudioResampler(format="s16", layout="mono", rate=self.sample_rate)
            chunks = []
            for frame in container.decode(audio=0):
                for rframe in resampler.resample(frame):
                    arr = rframe.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.int16))
            for rframe in resampler.resample(None):
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.int16))
            container.close()
            if chunks:
                return np.concatenate(chunks)
        except Exception:
            pass
        samples = np.frombuffer(raw, dtype=np.int16)
        return samples.copy() if samples.size else np.zeros(self.sample_rate // 2, dtype=np.int16)


TTS_REGISTRY.register("edge")(EdgeTTS)
TTS_REGISTRY.register("edgetts")(EdgeTTS)
