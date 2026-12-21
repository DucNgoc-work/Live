import asyncio
import json
from typing import Optional

import numpy as np
from aiohttp import WSMsgType, web

from utils.logger import get_logger

logger = get_logger("ASRServer")


def compute_rms_int16(pcm_bytes: bytes) -> float:
    if not pcm_bytes:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class ASRSessionBuffer:
    """Gom luồng PCM 16kHz mono int16 và tách câu theo khoảng lặng."""

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_threshold: float = 0.012,
        min_speech_sec: float = 0.6,
        max_buffer_sec: float = 12.0,
    ):
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.min_bytes = int(sample_rate * 2 * min_speech_sec)
        self.max_bytes = int(sample_rate * 2 * max_buffer_sec)
        self._buf = bytearray()
        self._silent_chunks = 0

    def append(self, pcm_bytes: bytes) -> Optional[bytes]:
        if not pcm_bytes:
            return None
        rms = compute_rms_int16(pcm_bytes)
        if rms >= self.silence_threshold:
            self._buf.extend(pcm_bytes)
            self._silent_chunks = 0
        elif len(self._buf) > 0:
            self._buf.extend(pcm_bytes)
            self._silent_chunks += 1

        if len(self._buf) >= self.max_bytes or (len(self._buf) >= self.min_bytes and self._silent_chunks >= 6):
            segment = bytes(self._buf)
            self._buf.clear()
            self._silent_chunks = 0
            return segment
        return None

    def flush(self) -> Optional[bytes]:
        if len(self._buf) < self.min_bytes:
            self._buf.clear()
            return None
        segment = bytes(self._buf)
        self._buf.clear()
        self._silent_chunks = 0
        return segment


class LocalASRRecognizer:
    """Tự động dùng faster-whisper nếu đã cài, ngược lại dùng chế độ phản hồi kiểm thử."""

    def __init__(self, model_size: str = "tiny", language: str = "vi"):
        self.language = language
        self._model = None
        try:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
            logger.info(f"Đã nạp faster-whisper ({model_size}) trên CPU.")
        except Exception:
            logger.info("Chưa cài faster-whisper; ASRServer chạy ở chế độ nhận luồng PCM dự phòng.")

    def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if self._model is not None:
            segments, _ = self._model.transcribe(audio, language=self.language)
            return " ".join(seg.text.strip() for seg in segments).strip()
        duration = len(audio) / float(sample_rate)
        return f"[ASR nhận {duration:.1f}s âm thanh - cài faster-whisper để nhận diện chữ]"


_recognizer: Optional[LocalASRRecognizer] = None


def get_recognizer() -> LocalASRRecognizer:
    global _recognizer
    if _recognizer is None:
        _recognizer = LocalASRRecognizer()
    return _recognizer


async def ws_asr_handler(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
    await ws.prepare(request)
    buf = ASRSessionBuffer()
    recognizer = get_recognizer()
    logger.info("Client ASR WebSocket đã kết nối.")

    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                segment = buf.append(msg.data)
                if segment:
                    text = await asyncio.to_thread(recognizer.transcribe, segment)
                    await ws.send_str(json.dumps({"text": text, "is_final": True}, ensure_ascii=False))
            elif msg.type == WSMsgType.TEXT:
                if msg.data.strip().lower() in ("eof", "flush", "stop"):
                    segment = buf.flush()
                    if segment:
                        text = await asyncio.to_thread(recognizer.transcribe, segment)
                        await ws.send_str(json.dumps({"text": text, "is_final": True}, ensure_ascii=False))
            elif msg.type == WSMsgType.ERROR:
                logger.warning(f"Lỗi ASR WebSocket: {ws.exception()}")
    finally:
        logger.info("Client ASR WebSocket đã ngắt kết nối.")
    return ws


def register_asr_routes(app: web.Application) -> None:
    app.router.add_get("/ws/asr", ws_asr_handler)


def create_asr_app() -> web.Application:
    app = web.Application()
    register_asr_routes(app)
    return app


if __name__ == "__main__":
    web.run_app(create_asr_app(), host="127.0.0.1", port=8031)


def setup_asr_routes(app: web.Application) -> None:
    register_asr_routes(app)
