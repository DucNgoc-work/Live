import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from avatars.wav2lip import audio as w2l_audio
from avatars.wav2lip.models.wav2lip import Wav2Lip
from registry import AVATAR_REGISTRY
from utils.logger import get_logger

logger = get_logger("Wav2LipAvatar")


@AVATAR_REGISTRY.register("wav2lip")
class Wav2LipAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 96):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="wav2lip", fps=fps, img_size=96)
        self.checkpoint_path = os.path.join("models", "wav2lip.pth")
        self.model = None
        self.load_model()

    def load_model(self):
        if not os.path.exists(self.checkpoint_path):
            logger.warning(f"Chưa có {self.checkpoint_path} -> dùng chế độ đồng bộ miệng dự phòng.")
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            clean_state = {k.replace("module.", ""): v for k, v in state.items()}
            model = Wav2Lip()
            model.load_state_dict(clean_state, strict=False)
            self.model = model.to(self.device).eval()
            logger.info(f"Đã nạp Wav2Lip thành công từ {self.checkpoint_path} trên {self.device.upper()}")
        except Exception as exc:
            logger.error(f"Lỗi nạp Wav2Lip ({self.checkpoint_path}): {exc}")
            self.model = None

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None:
            return self._audio_reactive_mouth(frame, idx, rms)
        if rms < 0.005:
            return frame

        try:
            mel = w2l_audio.melspectrogram(self.audio_16k)
            if mel.shape[1] < 16:
                mel = np.pad(mel, ((0, 0), (16 - mel.shape[1], 0)))
            mel_chunk = mel[:, -16:].astype(np.float32)

            box = self.get_face_yxyx(idx, frame.shape[:2])
            y1, y2, x1, x2 = box
            face = cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)

            img_masked = face.copy()
            img_masked[48:, :] = 0
            img_in = np.concatenate((img_masked, face), axis=2).astype(np.float32) / 255.0

            img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
            mel_t = torch.from_numpy(mel_chunk).unsqueeze(0).unsqueeze(0).to(self.device)

            pred = self.model(mel_t, img_t)[0].detach().cpu().numpy()
            pred = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            return self._blend_lower_face(frame, pred, box)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Wav2Lip -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
