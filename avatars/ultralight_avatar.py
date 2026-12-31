import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from registry import AVATAR_REGISTRY
from utils.device import autocast_fp16, on_gpu_thread
from utils.logger import get_logger

try:
    from config import CONFIG
except Exception:
    CONFIG = {}

logger = get_logger("UltralightAvatar")


@AVATAR_REGISTRY.register("ultralight")
class UltralightAvatar(BaseAvatar):
    batch_size = 8
    _gpu_attrs = ("model", "audio_feat")

    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 168):
        ul_cfg = ((CONFIG.get("avatar", {}) if isinstance(CONFIG, dict) else {}) or {}).get("ultralight", {}) or {}
        eff_size = int(ul_cfg.get("img_size", img_size or 168))
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="ultralight", fps=fps, img_size=eff_size)
        self.sharpen_amount = float(np.clip(ul_cfg.get("unsharp_strength", 0.28), 0.0, 1.2))
        self.detail_unsharp = float(np.clip(ul_cfg.get("detail_unsharp", 0.12), 0.0, 0.6))
        self.temporal_smooth = float(np.clip(ul_cfg.get("temporal_smooth", 0.20), 0.0, 0.45))
        self.max_frame_delta = float(np.clip(ul_cfg.get("max_frame_delta", 38.0), 0.0, 128.0))
        self.model = None
        self.audio_feat = None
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
                f"Ultralight chưa có checkpoint nhân vật ({candidates[0]} hoặc {candidates[1]} hoặc {candidates[-1]}) -> dùng đồng bộ miệng nhẹ."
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
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if isinstance(state, dict):
                state = {k.replace("module.", ""): v for k, v in state.items()}

            net = UltralightUNet(6, mode="hubert")
            net.load_state_dict(state, strict=False)
            self.model = net.to(self.device).eval()
            self.audio_feat = Audio2Feature()
            if self.device == "cuda":
                self.extract_audio_chunks(np.zeros(16000, dtype=np.float32), 8)
                for b in (4, self.batch_size):
                    self.infer_batch_preds([0] * b, [np.zeros((16, 1024), dtype=np.float32)] * b)
                torch.cuda.synchronize()
            logger.info(f"Đã nạp Ultralight từ {ckpt_path} trên {self.device.upper()}")
        except Exception as exc:
            logger.warning(f"Không nạp được Ultralight ({exc}) -> dùng đồng bộ miệng nhẹ.")
            self.model = None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.audio_feat is not None

    def extract_audio_chunks(self, pcm_16k: np.ndarray, n_frames: int, offset_ms: float = 0.0):
        """16 hàng HuBERT [c-8, c+8) quanh khung k, đúng cửa sổ của train_ultralight.py.
        HuBERT chạy theo đoạn 4 giây khi cần tới, nên câu dài không làm chậm khung đầu tiên."""
        return _LazyHubert(self.audio_feat, pcm_16k, n_frames, self.fps, offset_ms)

    @on_gpu_thread
    @torch.inference_mode()
    def infer_batch_preds(
        self, frame_indices: list[int], aud_chunks: list[np.ndarray], ref_indices: list[int] | None = None
    ) -> list[np.ndarray]:
        """ref_indices: khung tham chiếu khác khung đích (chỉ dùng khi đo độ khớp với miệng thật)."""
        if not self.ready or not frame_indices:
            return []
        crops = []
        for i in list(frame_indices) + list(ref_indices or []):
            y1, y2, x1, x2 = self.get_face_yxyx(i, self.frames[i].shape[:2])
            crops.append(cv2.resize(self.frames[i][y1:y2, x1:x2], (168, 168), interpolation=cv2.INTER_AREA))
        face_t = torch.from_numpy(np.stack([c[4:164, 4:164] for c in crops])).to(self.device)
        face_t = face_t.permute(0, 3, 1, 2).float() / 255.0
        n = len(frame_indices)
        crops = crops[:n]
        masked = face_t[:n].clone()
        masked[:, :, 5:151, 5:156] = 0.0
        face_t = face_t[-n:]
        aud_t = torch.from_numpy(np.stack(aud_chunks)).to(self.device).view(len(crops), 16, 32, 32)
        with autocast_fp16(self.device):
            pred = self.model(torch.cat((face_t, masked), dim=1), aud_t)
        pred = (pred.float().clamp(0, 1) * 255.0).round().to(torch.uint8)
        pred = pred.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        for crop, p in zip(crops, pred):
            crop[4:164, 4:164] = p
        return crops

    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        return self._frame_from_window(audio_chunk, force_lip)


class _LazyHubert:
    """Dãy đặc trưng theo khung hình, tính HuBERT từng đoạn 4 s (kèm 0.6 s ngữ cảnh hai bên)."""

    SEG = 200  # hàng 50 Hz
    CTX = 30
    HOP = 320

    def __init__(self, audio_feat, pcm_16k, n_frames: int, fps: int, offset_ms: float):
        self._feat = audio_feat
        pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        self._n_rows = int(np.ceil(pcm.size / self.HOP))
        self._pcm = np.pad(pcm, (0, self._n_rows * self.HOP - pcm.size + 400))
        # Chuẩn hoá một lần cho cả câu để các đoạn ghép liền nhau
        self._pcm = (self._pcm - pcm.mean()) / np.sqrt(pcm.var() + 1e-7)
        self._n = n_frames
        self._mult = 50.0 / fps
        self._shift = offset_ms / 20.0
        self._segs: dict[int, np.ndarray] = {}

    def __len__(self):
        return self._n

    @on_gpu_thread
    def _segment(self, s: int) -> np.ndarray:
        if s not in self._segs:
            r0 = max(0, s * self.SEG - self.CTX)
            r1 = min(self._n_rows, (s + 1) * self.SEG + self.CTX)
            rows = self._feat.encode_normalized(self._pcm[r0 * self.HOP:r1 * self.HOP + 80])
            a = s * self.SEG - r0
            self._segs[s] = rows[a:a + self.SEG]
        return self._segs[s]

    def __getitem__(self, k: int) -> np.ndarray:
        c = int(round(k * self._mult + self._shift))
        out = np.zeros((16, 1024), dtype=np.float32)
        for j, r in enumerate(range(c - 8, c + 8)):
            if 0 <= r < self._n_rows:
                seg = self._segment(r // self.SEG)
                if r % self.SEG < len(seg):
                    out[j] = seg[r % self.SEG]
        return out
