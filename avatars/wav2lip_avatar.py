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
        self._prev_pred: np.ndarray | None = None
        self._prev_box: tuple[int, int, int, int] | None = None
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
            w2l_audio.melspectrogram(np.zeros(6400, dtype=np.float32))
            if self.device == "cuda":
                with torch.no_grad():
                    _mel = torch.zeros((1, 1, 80, 16), device=self.device)
                    _img = torch.zeros((1, 6, 96, 96), device=self.device)
                    self.model(_mel, _img)
                    torch.cuda.synchronize()
            logger.info(f"Đã nạp Wav2Lip thành công từ {self.checkpoint_path} trên {self.device.upper()}")
        except Exception as exc:
            logger.error(f"Lỗi nạp Wav2Lip ({self.checkpoint_path}): {exc}")
            self.model = None

    def _infer_face(self, frame: np.ndarray, box: tuple[int, int, int, int], mel_t: torch.Tensor) -> np.ndarray:
        y1, y2, x1, x2 = box
        face = cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        img_masked = face.copy()
        img_masked[48:, :] = 0
        img_in = np.concatenate((img_masked, face), axis=2).astype(np.float32) / 255.0
        img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
        pred = self.model(mel_t, img_t)[0].detach().cpu().numpy()
        return np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)

    def reset_state(self):
        super().reset_state()
        self._prev_pred = None
        self._prev_box = None

    def compose_frame(self, frame_idx: int, pred_bgr: np.ndarray, blend_alpha: float = 1.0) -> np.ndarray:
        """Ghép ảnh mặt Wav2Lip (96x96 BGR) vào khung nền frame_idx với blend_alpha (hỗ trợ cross-fade cuối câu)."""
        safe_idx = max(0, min(len(self.frames) - 1, int(frame_idx)))
        frame = self.frames[safe_idx].copy()
        box = self.get_face_yxyx(safe_idx, frame.shape[:2])
        return self._blend_lower_face(frame, pred_bgr, box, frame_idx=safe_idx, blend_alpha=blend_alpha)

    @torch.no_grad()
    def get_frame_from_mel(
        self,
        mel_chunk: np.ndarray | None,
        active: bool = True,
        frame_idx: int | None = None,
        blend_alpha: float = 1.0,
    ) -> np.ndarray:
        """Nhép môi từ đúng mel spectrogram chuẩn Wav2Lip (80x16) đã cắt theo PTS khung hình."""
        if frame_idx is not None:
            idx = max(0, min(len(self.frames) - 1, int(frame_idx)))
            frame = self.frames[idx].copy()
        else:
            idx, frame = self.next_base_frame()
        if not active or mel_chunk is None or self.model is None:
            self._prev_pred = None
            self._prev_box = None
            self.audio_16k[:] = 0.0
            return frame
        try:
            mc = np.asarray(mel_chunk, dtype=np.float32)
            if mc.shape[1] < 16:
                mc = np.pad(mc, ((0, 0), (0, 16 - mc.shape[1])), mode="constant")
            elif mc.shape[1] > 16:
                mc = mc[:, :16]
            box = self.get_face_yxyx(idx, frame.shape[:2])
            mel_t = torch.from_numpy(mc).unsqueeze(0).unsqueeze(0).to(self.device)
            pred = self._infer_face(frame, box, mel_t)

            box_stable = (
                self._prev_box is not None
                and all(abs(box[i] - self._prev_box[i]) <= 3 for i in range(4))
            )
            if box_stable and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                pred = cv2.addWeighted(pred, 0.92, self._prev_pred, 0.08, 0)
            self._prev_pred = pred.copy()
            self._prev_box = box
            return self._blend_lower_face(frame, pred, box, frame_idx=idx, blend_alpha=blend_alpha)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Wav2Lip (mel) -> giữ khung gốc: {exc}")
            return frame

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None:
            return self._audio_reactive_mouth(frame, idx, rms)

        # Khi im lặng (audio_chunk=None hoặc RMS thấp): khép miệng ngay lập tức về ảnh gốc sắc nét
        if audio_chunk is None or (not force_lip and rms < 0.008):
            self._prev_pred = None
            self._prev_box = None
            self.audio_16k[:] = 0.0
            return frame

        try:
            box = self.get_face_yxyx(idx, frame.shape[:2])
            mel = w2l_audio.melspectrogram(self.audio_16k)
            if mel.shape[1] < 16:
                mel = np.pad(mel, ((0, 0), (16 - mel.shape[1], 0)))
            mel_chunk = mel[:, -16:].astype(np.float32)
            mel_t = torch.from_numpy(mel_chunk).unsqueeze(0).unsqueeze(0).to(self.device)
            pred = self._infer_face(frame, box, mel_t)

            # Lọc mượt nhẹ giữa 2 khung liên tiếp; bỏ qua nếu hộp mặt dịch > 3px để tránh bóng mờ/nhòe môi
            box_stable = (
                self._prev_box is not None
                and all(abs(box[i] - self._prev_box[i]) <= 3 for i in range(4))
            )
            if box_stable and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                pred = cv2.addWeighted(pred, 0.92, self._prev_pred, 0.08, 0)
            self._prev_pred = pred.copy()
            self._prev_box = box

            return self._blend_lower_face(frame, pred, box, frame_idx=idx, blend_alpha=1.0)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Wav2Lip -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
