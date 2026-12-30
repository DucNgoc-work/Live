import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from avatars.wav2lip import audio as w2l_audio
from avatars.wav2lip.models.wav2lip import Wav2Lip
from registry import AVATAR_REGISTRY
from utils.device import autocast_fp16, on_gpu_thread
from utils.logger import get_logger

logger = get_logger("Wav2LipAvatar")


# Bộ dữ liệu huấn luyện Wav2Lip ghép khung k với mel bắt đầu SỚM hơn khung đó, còn mã suy luận gốc bắt đầu
# đúng tại khung k nên miệng đi trước tiếng. Đo sai số với miệng thật trên video gốc của 5 nhân vật:
# cực tiểu nằm trong khoảng -40..0 ms, trung bình khoảng -25 ms.
MEL_OFFSET_MS = -25.0
MEL_STEP = 16
MEL_SILENCE = -4.0


@AVATAR_REGISTRY.register("wav2lip")
class Wav2LipAvatar(BaseAvatar):
    batch_size = 8
    tight_mask = True
    sharpen_amount = 0.2  # ảnh gốc chỉ 96x96: làm nét mạnh hơn sẽ vỡ răng
    _gpu_attrs = ("model",)

    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 96):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="wav2lip", fps=fps, img_size=96)
        self.checkpoint_path = os.path.join("models", "wav2lip.pth")
        self.model = None
        self.load_model()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load_model(self):
        if not os.path.exists(self.checkpoint_path):
            logger.warning(f"Chưa có {self.checkpoint_path} -> dùng chế độ đồng bộ miệng dự phòng.")
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            clean_state = {k.replace("module.", ""): v for k, v in state.items()}
            model = Wav2Lip()
            model.load_state_dict(clean_state, strict=False)
            self.model = model.to(self.device).eval()
            w2l_audio.melspectrogram(np.zeros(6400, dtype=np.float32))
            if self.device == "cuda":
                # Làm nóng đúng các cỡ lô sẽ dùng để câu đầu tiên không bị khựng
                silent = np.full((80, MEL_STEP), MEL_SILENCE, dtype=np.float32)
                for b in (4, self.batch_size):
                    self.infer_batch_preds([0] * b, [silent] * b)
                torch.cuda.synchronize()
            logger.info(f"Đã nạp Wav2Lip thành công từ {self.checkpoint_path} trên {self.device.upper()}")
        except Exception as exc:
            logger.error(f"Lỗi nạp Wav2Lip ({self.checkpoint_path}): {exc}")
            self.model = None

    def extract_audio_chunks(self, pcm_16k: np.ndarray, n_frames: int, offset_ms: float = 0.0) -> list[np.ndarray]:
        """Mel 80x16 cho từng khung hình; ngoài biên câu nói đệm bằng giá trị im lặng (-4)."""
        mel = w2l_audio.melspectrogram(np.asarray(pcm_16k, dtype=np.float32)).astype(np.float32)
        pad = 2 * MEL_STEP
        mel = np.pad(mel, ((0, 0), (pad, pad)), constant_values=MEL_SILENCE)
        shift = (MEL_OFFSET_MS + offset_ms) * 0.08
        out = []
        for k in range(n_frames):
            start = int(round(k * 80.0 / self.fps + shift)) + pad
            start = max(0, min(mel.shape[1] - MEL_STEP, start))
            out.append(mel[:, start:start + MEL_STEP])
        return out

    def _aligned_crop(self, i: int) -> np.ndarray:
        """Mặt 96x96 đã xoay thẳng hai mắt."""
        frame = self.frames[i]
        if self._mouth_geom is None:
            y1, y2, x1, x2 = self.get_face_yxyx(i, frame.shape[:2])
            return cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        # Lấy mẫu dày gấp 3 rồi thu nhỏ theo diện tích để không bị răng cưa
        big = cv2.warpAffine(
            frame, self._mouth_geom[4][i] * 288.0, (288, 288), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return cv2.resize(big, (96, 96), interpolation=cv2.INTER_AREA)

    def _pred_to_box(self, pred_face, frame_idx, box):
        if self._mouth_geom is None or frame_idx is None:
            return super()._pred_to_box(pred_face, frame_idx, box)
        y1, y2, x1, x2 = box
        size = float(pred_face.shape[0])
        to_pred = np.vstack([self._mouth_geom[4][frame_idx] * size, [0.0, 0.0, 1.0]])
        # Tâm điểm ảnh lệch nửa pixel giữa hai lưới
        to_pred[:2, 2] -= 0.5
        inv = np.linalg.inv(to_pred)[:2]
        inv[:, 2] -= (x1, y1)
        return cv2.warpAffine(
            pred_face, inv, (x2 - x1, y2 - y1), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )

    @on_gpu_thread
    @torch.inference_mode()
    def infer_batch_preds(
        self, frame_indices: list[int], aud_chunks: list[np.ndarray], ref_indices: list[int] | None = None
    ) -> list[np.ndarray]:
        """ref_indices: khung tham chiếu khác khung đích (chỉ dùng khi đo độ khớp với miệng thật)."""
        if self.model is None or not frame_indices:
            return []
        faces = []
        for i in list(frame_indices) + list(ref_indices or []):
            faces.append(self._aligned_crop(i))
        face_t = torch.from_numpy(np.stack(faces)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        n = len(frame_indices)
        masked = face_t[:n].clone()
        masked[:, :, 48:] = 0.0
        face_t = face_t[-n:]
        mel_t = torch.from_numpy(np.stack(aud_chunks)).unsqueeze(1).to(self.device)
        with autocast_fp16(self.device):
            pred = self.model(mel_t, torch.cat((masked, face_t), dim=1))
        pred = (pred.float().clamp(0, 1) * 255.0).round().to(torch.uint8)
        return list(pred.permute(0, 2, 3, 1).contiguous().cpu().numpy())

    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        return self._frame_from_window(audio_chunk, force_lip)
