import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from typing import Optional
import aiohttp


class TencentTTS:
    """Chuyển văn bản thành giọng nói qua Tencent Cloud TTS (TC3-HMAC-SHA256)."""

    def __init__(
        self,
        secret_id: Optional[str] = None,
        secret_key: Optional[str] = None,
        voice_type: int = 101001,
        region: str = "ap-guangzhou",
    ):
        self.secret_id = secret_id or os.getenv("TENCENT_SECRET_ID", "")
        self.secret_key = secret_key or os.getenv("TENCENT_SECRET_KEY", "")
        self.voice_type = voice_type
        self.region = region

    def _sign_headers(self, payload_str: str) -> dict:
        service, host = "tts", "tts.tencentcloudapi.com"
        timestamp = int(time.time())
        date = time.strftime("%Y-%m-%d", time.gmtime(timestamp))
        hashed_payload = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
        canonical_req = (
            f"POST\n/\n\ncontent-type:application/json; charset=utf-8\nhost:{host}\n\n"
            f"content-type;host\n{hashed_payload}"
        )
        scope = f"{date}/{service}/tc3_request"
        string_to_sign = (
            f"TC3-HMAC-SHA256\n{timestamp}\n{scope}\n"
            f"{hashlib.sha256(canonical_req.encode('utf-8')).hexdigest()}"
        )
        secret_date = hmac.new(f"TC3{self.secret_key}".encode("utf-8"), date.encode("utf-8"), hashlib.sha256).digest()
        secret_service = hmac.new(secret_date, service.encode("utf-8"), hashlib.sha256).digest()
        secret_signing = hmac.new(secret_service, b"tc3_request", hashlib.sha256).digest()
        signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
        auth = (
            f"TC3-HMAC-SHA256 Credential={self.secret_id}/{scope}, "
            f"SignedHeaders=content-type;host, Signature={signature}"
        )
        return {
            "Authorization": auth,
            "Content-Type": "application/json; charset=utf-8",
            "Host": host,
            "X-TC-Action": "TextToVoice",
            "X-TC-Timestamp": str(timestamp),
            "X-TC-Version": "2019-08-23",
            "X-TC-Region": self.region,
        }

    async def synthesize_bytes(self, text: str, voice: str = "") -> bytes:
        if not self.secret_id or not self.secret_key:
            raise RuntimeError("Thiếu TENCENT_SECRET_ID hoặc TENCENT_SECRET_KEY.")
        payload = {
            "Text": text,
            "SessionId": uuid.uuid4().hex,
            "VoiceType": int(voice) if voice.isdigit() else self.voice_type,
            "Codec": "wav",
            "SampleRate": 16000,
        }
        payload_str = json.dumps(payload, ensure_ascii=False)
        headers = self._sign_headers(payload_str)
        async with aiohttp.ClientSession() as session:
            async with session.post("https://tts.tencentcloudapi.com", data=payload_str, headers=headers, timeout=30) as resp:
                data = await resp.json()
                audio_b64 = data.get("Response", {}).get("Audio")
                if not audio_b64:
                    raise RuntimeError(f"TencentTTS lỗi: {data}")
                return base64.b64decode(audio_b64)
