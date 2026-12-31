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

try:
    from config import CONFIG
except Exception:
    CONFIG = {}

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
        w2l_cfg = ((CONFIG.get("avatar", {}) if isinstance(CONFIG, dict) else {}) or {}).get("wav2lip", {}) or {}
        prefer_gan = bool(w2l_cfg.get("prefer_gan", True))
        gan_path = os.path.join("models", "wav2lip_gan.pth")
        base_path = os.path.join("models", "wav2lip.pth")
        if prefer_gan and os.path.isfile(gan_path):
            self.checkpoint_path = gan_path
        else:
            if prefer_gan and os.path.isfile(base_path):
                logger.info("Không tìm thấy models/wav2lip_gan.pth -> dùng models/wav2lip.pth.")
            self.checkpoint_path = base_path
        self.sharpen_amount = float(np.clip(w2l_cfg.get("unsharp_strength", 0.30), 0.0, 1.2))
        self.detail_unsharp = float(np.clip(w2l_cfg.get("detail_unsharp", 0.15), 0.0, 0.6))
        self.temporal_smooth = float(np.clip(w2l_cfg.get("temporal_smooth", 0.15), 0.0, 0.45))
        raw_pads = w2l_cfg.get("pads", [0, 10, 0, 0])
        if isinstance(raw_pads, (list, tuple)) and len(raw_pads) == 4:
            self.pads = tuple(int(p) for p in raw_pads)
        else:
            self.pads = (0, 10, 0, 0)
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
        """Mel 80x16 cho từng khung hình; chuẩn hóa peak 0.90 đồng nhất và đệm im lặng (-4) ngoài biên."""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size:
            peak = float(np.max(np.abs(arr)))
            if peak > 1e-3:
                arr = arr * (0.90 / peak)
        mel = w2l_audio.melspectrogram(arr).astype(np.float32)
        pad = 2 * MEL_STEP
        mel = np.pad(mel, ((0, 0), (pad, pad)), constant_values=MEL_SILENCE)
        shift = (MEL_OFFSET_MS + offset_ms) * 0.08
        out = []
        for k in range(n_frames):
            start = int(round(k * 80.0 / self.fps + shift)) + pad
            start = max(0, min(mel.shape[1] - MEL_STEP, start))
            out.append(mel[:, start:start + MEL_STEP])
        return out

    def _wav2lip_matrix(self, i: int) -> np.ndarray | None:
        """Ma trận 2x3 chuẩn hóa frame -> [0,1]x[0,1] có tính self.pads, dùng chung cho crop và warp ngược."""
        if self._mouth_geom is None:
            return None
        m = self._mouth_geom[4][i].astype(np.float64, copy=True)
        pt, pb, pl, pr = self.pads
        # Chuẩn hóa biên pad theo khung tham chiếu 256px (giới hạn nhẹ để mắt & miệng luôn thẳng hàng)
        dt = float(np.clip(pt / 256.0, -0.06, 0.08))
        db = float(np.clip(pb / 256.0, -0.06, 0.10))
        dl = float(np.clip(pl / 256.0, -0.06, 0.08))
        dr = float(np.clip(pr / 256.0, -0.06, 0.08))
        sx = 1.0 / max(0.8, 1.0 + dl + dr)
        sy = 1.0 / max(0.8, 1.0 + dt + db)
        m[0, :] *= sx
        m[0, 2] += dl * sx
        m[1, :] *= sy
        m[1, 2] += dt * sy
        return m.astype(np.float32)

    def _aligned_crop(self, i: int) -> np.ndarray:
        """Mặt 96x96 đã xoay thẳng hai mắt."""
        frame = self.frames[i]
        mat = self._wav2lip_matrix(i)
        if mat is None:
            y1, y2, x1, x2 = self.get_face_yxyx(i, frame.shape[:2])
            H, W = frame.shape[:2]
            fh, fw = max(1, y2 - y1), max(1, x2 - x1)
            pt, pb, pl, pr = self.pads
            y1 = max(0, y1 - int(round(pt * fh / 256.0)))
            y2 = min(H, y2 + int(round(pb * fh / 256.0)))
            x1 = max(0, x1 - int(round(pl * fw / 256.0)))
            x2 = min(W, x2 + int(round(pr * fw / 256.0)))
            return cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        # Lấy mẫu dày gấp 3 rồi thu nhỏ theo diện tích để không bị răng cưa
        big = cv2.warpAffine(
            frame, mat * 288.0, (288, 288), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return cv2.resize(big, (96, 96), interpolation=cv2.INTER_AREA)

    def _pred_to_box(self, pred_face, frame_idx, box):
        if frame_idx is None:
            return super()._pred_to_box(pred_face, frame_idx, box)
        mat = self._wav2lip_matrix(frame_idx)
        if mat is None:
            return super()._pred_to_box(pred_face, frame_idx, box)
        y1, y2, x1, x2 = box
        size = float(pred_face.shape[0])
        to_pred = np.vstack([mat * size, [0.0, 0.0, 1.0]])
        # Tâm điểm ảnh lệch nửa pixel giữa hai lưới
        to_pred[:2, 2] -= 0.5
        inv = np.linalg.inv(to_pred)[:2]
        inv[:, 2] -= (x1, y1)
        return cv2.warpAffine(
            pred_face, inv, (x2 - x1, y2 - y1), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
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
