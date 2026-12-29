import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from avatars.wav2lip import audio as w2l_audio
from avatars.wav2lip.models.wav2lip import Wav2Lip
from config import CONFIG
from registry import AVATAR_REGISTRY
from utils.logger import get_logger

logger = get_logger("Wav2LipAvatar")


@AVATAR_REGISTRY.register("wav2lip")
class Wav2LipAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 96):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="wav2lip", fps=fps, img_size=96)
        w2l_cfg = (CONFIG.get("avatar", {}) or {}).get("wav2lip", {}) or {}
        raw_pads = w2l_cfg.get("pads", [0, 10, 0, 0])
        if isinstance(raw_pads, (list, tuple)) and len(raw_pads) == 4:
            self.pads = tuple(int(v) for v in raw_pads)
        else:
            self.pads = (0, 10, 0, 0)
        self.mel_step_size = max(8, int(w2l_cfg.get("mel_step_size", 16)))
        self.prefer_gan = bool(w2l_cfg.get("prefer_gan", True))
        self.unsharp_strength = float(w2l_cfg.get("unsharp_strength", 0.40))
        self.detail_unsharp = float(w2l_cfg.get("detail_unsharp", 0.12))
        self.temporal_smooth = max(0.0, min(0.35, float(w2l_cfg.get("temporal_smooth", 0.0))))
        self._in_muxed_sentence: bool = False

        self.checkpoint_path = self._resolve_checkpoint_path()
        self.model = None
        self._prev_pred: np.ndarray | None = None
        self.load_model()

    def _resolve_checkpoint_path(self) -> str:
        """Ưu tiên trọng số độ phân giải cao nhất: wav2lip256.pth -> wav2lip_gan.pth -> wav2lip.pth."""
        hd_candidates = [
            os.path.join("models", "wav2lip256.pth"),
            os.path.join("models", "wav2lip", "wav2lip256.pth"),
        ]
        gan_candidates = [
            os.path.join("models", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip", "wav2lip_gan.pth"),
        ]
        std_candidates = [
            os.path.join("models", "wav2lip.pth"),
            os.path.join("models", "wav2lip", "wav2lip.pth"),
        ]
        search_order = hd_candidates + ((gan_candidates + std_candidates) if self.prefer_gan else (std_candidates + gan_candidates))
        for p in search_order:
            if os.path.isfile(p):
                return p
        return std_candidates[0]

    def load_model(self):
        if not os.path.exists(self.checkpoint_path):
            logger.warning(f"Chưa có {self.checkpoint_path} -> dùng chế độ đồng bộ miệng dự phòng.")
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            clean_state = {k.replace("module.", ""): v for k, v in state.items()}
            model = Wav2Lip()
            missing, unexpected = model.load_state_dict(clean_state, strict=False)
            if missing or unexpected:
                logger.warning(f"Wav2Lip load_state_dict chênh lệch key: missing={len(missing)}, unexpected={len(unexpected)}")
            self.model = model.to(self.device).eval()
            bn = os.path.basename(self.checkpoint_path).lower()
            is_hd = "256" in bn
            is_gan = "gan" in bn
            variant = "256x256 HD" if is_hd else ("96x96 GAN" if is_gan else "96x96 Standard")
            if is_hd:
                self.img_size = 256
            if not is_gan and not is_hd and self.prefer_gan:
                logger.info(
                    "Đang dùng models/wav2lip.pth (96x96 Standard). Đặt thêm models/wav2lip256.pth hoặc models/wav2lip_gan.pth để tăng độ nét răng/môi tối đa."
                )
            logger.info(
                f"Đã nạp Wav2Lip ({variant}, pads={self.pads}, mel_step={self.mel_step_size}, unsharp={self.unsharp_strength:.2f}) "
                f"từ {self.checkpoint_path} trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.error(f"Lỗi nạp Wav2Lip ({self.checkpoint_path}): {exc}")
            self.model = None

    def _get_wav2lip_box(self, idx: int, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """Áp dụng pads=[top, bottom, left, right] chuẩn Wav2Lip (tỉ lệ theo kích thước mặt để không mất cằm)."""
        base_y1, base_y2, base_x1, base_x2 = self.get_face_yxyx(
            idx, frame_shape, add_default_bottom_pad=False
        )
        H, W = frame_shape
        scale = max(0.5, (base_y2 - base_y1) / 200.0)
        pt, pb, pl, pr = [int(round(v * scale)) for v in self.pads]
        y1 = max(0, base_y1 - pt)
        y2 = min(H, base_y2 + pb)
        x1 = max(0, base_x1 - pl)
        x2 = min(W, base_x2 + pr)
        return self.smooth_box_ema((y1, y2, x1, x2), frame_shape, alpha=0.75)

    def _extract_center_mel(self, audio_16k: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa âm thanh 16kHz mono float32 [-1, 1] và cắt đúng cửa sổ Mel-Spectrogram
        16 bước (80x16, hop=200 => 12.5ms/bước) khớp co-articulation look-ahead gốc của Wav2Lip
        ([t_i - 25ms, t_i + 175ms] quanh khung hình t_i).
        """
        wav = np.clip(np.asarray(audio_16k, dtype=np.float32).reshape(-1), -1.0, 1.0)
        mel = w2l_audio.melspectrogram(wav)
        if mel.shape[1] < self.mel_step_size:
            pad_total = self.mel_step_size - mel.shape[1]
            pad_l = pad_total // 2
            pad_r = pad_total - pad_l
            mel = np.pad(mel, ((0, 0), (pad_l, pad_r)))
        center = mel.shape[1] // 2
        start = max(0, min(mel.shape[1] - self.mel_step_size, center - 2))
        return mel[:, start : start + self.mel_step_size].astype(np.float32)

    def _infer_face(self, frame: np.ndarray, box: tuple[int, int, int, int], mel_t: torch.Tensor) -> np.ndarray:
        y1, y2, x1, x2 = box
        face = cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        img_masked = face.copy()
        img_masked[48:, :] = 0
        img_in = np.concatenate((img_masked, face), axis=2).astype(np.float32) / 255.0
        img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
        pred = self.model(mel_t, img_t)[0].detach().cpu().numpy()
        return np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)

    @torch.inference_mode()
    def render_batch(self, audio_windows_48k: list[np.ndarray], force_lip: bool = False) -> list[np.ndarray]:
        """Suy luận gộp theo lô (batch_size=2 giúp giảm ~40% thời gian suy luận mỗi frame trên CPU)."""
        if not audio_windows_48k:
            return []
        if self.model is None or len(audio_windows_48k) == 1:
            return [self.get_frame(w, force_lip=force_lip) for w in audio_windows_48k]

        out_frames: list[np.ndarray | None] = [None] * len(audio_windows_48k)
        active_indices: list[int] = []
        active_meta = []
        img_batch = []
        mel_batch = []

        for i, w in enumerate(audio_windows_48k):
            idx, frame = self.next_base_frame()
            rms = self.update_audio_48k(w)
            speaking, alpha = self._step_speech_state(rms, force_lip)
            if alpha <= 0.01 and not self._building_idle and not getattr(self, "_in_muxed_sentence", False):
                self._prev_pred = None
                out_frames[i] = self.next_idle_frame()
                continue
            box = self._get_wav2lip_box(idx, frame.shape[:2])
            if not speaking and not getattr(self, "_in_muxed_sentence", False) and self._last_fade_pred is not None:
                out_frames[i] = self._blend_lower_face(
                    frame,
                    self._last_fade_pred,
                    box,
                    frame_idx=idx,
                    mouth_center_y_ratio=0.77,
                    mouth_rx_ratio=0.22,
                    mouth_ry_ratio=0.125,
                    top_cut_ratio=0.60,
                    feather_ratio=0.065,
                    unsharp_strength=self.unsharp_strength,
                    detail_unsharp=self.detail_unsharp,
                    suppress_magenta=True,
                    blend_scale=alpha,
                )
                continue
            y1, y2, x1, x2 = box
            face = cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
            img_masked = face.copy()
            img_masked[48:, :] = 0
            img_in = np.concatenate((img_masked, face), axis=2).astype(np.float32) / 255.0
            img_batch.append(np.transpose(img_in, (2, 0, 1)))
            mel_batch.append(self._extract_center_mel(self.audio_16k)[None, :, :])
            active_indices.append(i)
            active_meta.append((idx, frame, box, alpha))

        if active_meta:
            img_t = torch.from_numpy(np.stack(img_batch, axis=0)).to(self.device)
            mel_t = torch.from_numpy(np.stack(mel_batch, axis=0)).to(self.device)
            preds = self.model(mel_t, img_t).detach().cpu().numpy()

            for j, (idx, frame, box, alpha) in enumerate(active_meta):
                pred = np.clip(np.transpose(preds[j], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred
                out_frames[active_indices[j]] = self._blend_lower_face(
                    frame,
                    pred,
                    box,
                    frame_idx=idx,
                    mouth_center_y_ratio=0.77,
                    mouth_rx_ratio=0.25,
                    mouth_ry_ratio=0.145,
                    top_cut_ratio=0.58,
                    feather_ratio=0.065,
                    unsharp_strength=self.unsharp_strength,
                    detail_unsharp=self.detail_unsharp,
                    suppress_magenta=True,
                    blend_scale=1.0 if getattr(self, "_in_muxed_sentence", False) else alpha,
                )
        return [f for f in out_frames if f is not None]

    @torch.inference_mode()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None:
            return self._audio_reactive_mouth(frame, idx, rms)

        speaking, alpha = self._step_speech_state(rms, force_lip)
        if alpha <= 0.01 and not getattr(self, "_in_muxed_sentence", False):
            self._prev_pred = None
            return frame if self._building_idle else self.next_idle_frame()

        try:
            box = self._get_wav2lip_box(idx, frame.shape[:2])
            if not speaking and not getattr(self, "_in_muxed_sentence", False) and self._last_fade_pred is not None:
                pred = self._last_fade_pred
            else:
                mel_chunk = self._extract_center_mel(self.audio_16k)
                mel_t = torch.from_numpy(mel_chunk).unsqueeze(0).unsqueeze(0).to(self.device)
                pred = self._infer_face(frame, box, mel_t)

                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred

            return self._blend_lower_face(
                frame,
                pred,
                box,
                frame_idx=idx,
                mouth_center_y_ratio=0.77,
                mouth_rx_ratio=0.22,
                mouth_ry_ratio=0.125,
                top_cut_ratio=0.60,
                feather_ratio=0.065,
                unsharp_strength=self.unsharp_strength,
                detail_unsharp=self.detail_unsharp,
                suppress_magenta=True,
                blend_scale=1.0 if getattr(self, "_in_muxed_sentence", False) else alpha,
            )
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Wav2Lip -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
