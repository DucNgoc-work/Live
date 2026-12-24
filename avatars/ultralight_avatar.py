import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from registry import AVATAR_REGISTRY
from utils.logger import get_logger

logger = get_logger("UltralightAvatar")


@AVATAR_REGISTRY.register("ultralight")
class UltralightAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 160):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="ultralight", fps=fps, img_size=160)
        self.model = None
        self.audio_feat = None
        self.load_model()

    def load_model(self):
        candidates = [
            os.path.join("models", "ultralight", f"{self.avatar_id}.pth"),
            os.path.join("models", "ultralight.pth"),
        ]
        ckpt_path = next((p for p in candidates if os.path.exists(p)), None)
        hubert_dir = os.path.join("models", "hubert-large-ls960-ft")

        if not ckpt_path or not os.path.isdir(hubert_dir):
            logger.warning(
                f"Ultralight chưa có checkpoint nhân vật ({candidates[0]} hoặc {candidates[1]}) -> dùng đồng bộ miệng nhẹ."
            )
            return

        try:
            from avatars.ultralight.unet import Model as UltralightUNet
            from avatars.ultralight.audio2feature import Audio2Feature

            net = UltralightUNet(6, mode="hubert")
            state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            net.load_state_dict(state, strict=False)
            self.model = net.to(self.device).eval()
            self.audio_feat = Audio2Feature()
            logger.info(f"Đã nạp Ultralight từ {ckpt_path} trên {self.device.upper()}")
        except Exception as exc:
            logger.warning(f"Không nạp được Ultralight ({exc}) -> dùng đồng bộ miệng nhẹ.")
            self.model = None

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None or self.audio_feat is None:
            return self._audio_reactive_mouth(frame, idx, rms)
        if rms < 0.012:
            return frame

        try:
            feat = self.audio_feat.get_hubert_from_16k_speech(self.audio_16k)
            if isinstance(feat, torch.Tensor):
                feat = feat.detach().cpu().numpy()
            feat = np.asarray(feat, dtype=np.float32)
            if feat.ndim == 3:
                feat = feat[0]
            if feat.shape[0] < 16:
                feat = np.pad(feat, ((16 - feat.shape[0], 0), (0, 0)))
            a_win = feat[-16:].reshape(1, 32, 16, 16) if feat.size >= 32 * 16 * 16 else None
            if a_win is None:
                return self._audio_reactive_mouth(frame, idx, rms)

            box = self.get_face_yxyx(idx, frame.shape[:2])
            y1, y2, x1, x2 = box
            face = cv2.resize(frame[y1:y2, x1:x2], (160, 160), interpolation=cv2.INTER_AREA)
            masked = face.copy()
            masked[80:, :] = 0
            img_in = np.concatenate((face, masked), axis=2).astype(np.float32) / 255.0
            img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
            aud_t = torch.from_numpy(a_win).to(self.device)

            pred = self.model(img_t, aud_t)[0].detach().cpu().numpy()
            pred = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            return self._blend_lower_face(frame, pred, box)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Ultralight -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
