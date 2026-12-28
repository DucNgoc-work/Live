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
        self._prev_pred: np.ndarray | None = None
        self.load_model()

    def load_model(self):
        candidates = [
            os.path.join(self.avatar_dir, "ultralight.pth"),
            os.path.join("models", "ultralight", f"{self.avatar_id}.pth"),
            os.path.join("models", "ultralight", self.avatar_id, "ultralight.pth"),
            os.path.join("models", "ultralight.pth"),
        ]
        ckpt_path = next((p for p in candidates if os.path.isfile(p)), None)
        hubert_dir = os.path.join("models", "hubert-large-ls960-ft")

        if not ckpt_path:
            logger.warning(
                f"Ultralight chưa có checkpoint nhân vật ({candidates[0]} hoặc {candidates[1]}) -> chạy scripts/train_ultralight.py --avatar_id {self.avatar_id} trên GPU."
            )
            return

        if not os.path.isdir(hubert_dir):
            logger.warning(
                f"Ultralight thiếu thư mục HuBERT ({hubert_dir}) -> dùng đồng bộ miệng nhẹ."
            )
            return

        try:
            from avatars.ultralight.unet import Model as UltralightUNet
            from avatars.ultralight.audio2feature import Audio2Feature

            state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            if isinstance(state, dict):
                if "state_dict" in state:
                    state = state["state_dict"]
                elif "model" in state and isinstance(state["model"], dict):
                    state = state["model"]
                state = {k.replace("module.", ""): v for k, v in state.items()}

            net = UltralightUNet(6, mode="hubert")
            missing, unexpected = net.load_state_dict(state, strict=False)
            if missing or unexpected:
                logger.warning(
                    f"Ultralight load_state_dict chênh lệch key: missing={len(missing)}, unexpected={len(unexpected)}"
                )
            self.model = net.to(self.device).eval()
            self.audio_feat = Audio2Feature(model_path=hubert_dir)
            logger.info(
                f"Đã nạp Ultralight ({len(state)} tensors, missing={len(missing)}) từ {ckpt_path} trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.warning(f"Không nạp được Ultralight ({exc}) -> dùng đồng bộ miệng nhẹ.")
            self.model = None

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None or self.audio_feat is None:
            return self._audio_reactive_mouth(frame, idx, rms)
        if not force_lip and rms < 0.005:
            self._prev_pred = None
            return frame

        try:
            feat = self.audio_feat.get_hubert_from_16k_speech(self.audio_16k)
            if isinstance(feat, torch.Tensor):
                feat = feat.detach().cpu().numpy()
            feat = np.asarray(feat, dtype=np.float32)
            if feat.ndim == 3:
                feat = feat[0]
            if feat.ndim != 2 or feat.shape[0] == 0:
                return self._audio_reactive_mouth(frame, idx, rms)

            win = feat[-16:]
            if win.shape[0] < 16:
                win = np.pad(win, ((16 - win.shape[0], 0), (0, 0)))
            if win.size != 16 * 32 * 32:
                return self._audio_reactive_mouth(frame, idx, rms)
            a_win = win.reshape(1, 16, 32, 32)

            box = self.get_face_yxyx(idx, frame.shape[:2])
            y1, y2, x1, x2 = box
            crop_168 = cv2.resize(frame[y1:y2, x1:x2], (168, 168), interpolation=cv2.INTER_AREA)
            face = crop_168[4:164, 4:164].copy()
            masked = face.copy()
            cv2.rectangle(masked, (5, 5), (155, 150), (0, 0, 0), -1)

            img_in = np.concatenate((face, masked), axis=2).astype(np.float32) / 255.0
            img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
            aud_t = torch.from_numpy(a_win).to(self.device)

            pred = self.model(img_t, aud_t)[0].detach().cpu().numpy()
            pred = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            crop_168[4:164, 4:164] = pred

            if self._prev_pred is not None and self._prev_pred.shape == crop_168.shape:
                crop_168 = cv2.addWeighted(crop_168, 0.82, self._prev_pred, 0.18, 0)
            self._prev_pred = crop_168.copy()

            return self._blend_lower_face(frame, crop_168, box)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Ultralight -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
