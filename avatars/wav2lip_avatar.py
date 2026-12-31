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
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 96, model_name: str = "wav2lip"):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="wav2lip", fps=fps, img_size=96)
        w2l_cfg = (CONFIG.get("avatar", {}) or {}).get("wav2lip", {}) or {}
        raw_pads = w2l_cfg.get("pads", [0, 10, 0, 0])
        if isinstance(raw_pads, (list, tuple)) and len(raw_pads) == 4:
            self.pads = tuple(int(v) for v in raw_pads)
        else:
            self.pads = (0, 10, 0, 0)
        self.mel_step_size = max(8, int(w2l_cfg.get("mel_step_size", 16)))
        self.prefer_gan = bool(w2l_cfg.get("prefer_gan", False))
        self.unsharp_strength = float(w2l_cfg.get("unsharp_strength", 0.45))
        self.detail_unsharp = float(w2l_cfg.get("detail_unsharp", 0.12))
        self.temporal_smooth = max(0.0, min(0.35, float(w2l_cfg.get("temporal_smooth", 0.0))))
        self._in_muxed_sentence: bool = False

        self.checkpoint_path = self._resolve_checkpoint_path()
        self.model = None
        self._prev_pred: np.ndarray | None = None
        self.load_model()

    def _resolve_checkpoint_path(self) -> str:
        """
        Chọn trọng số cho slot Wav2Lip (ưu tiên active_weight cấu hình -> wav2lip256.pth -> wav2lip_gan.pth -> wav2lip.pth).
        """
        w2l_cfg = (CONFIG.get("avatar", {}) or {}).get("wav2lip", {}) or {}
        active_w = str(w2l_cfg.get("active_weight") or "").strip()
        if active_w:
            for base_dir in ("models", os.path.join("models", "wav2lip")):
                custom_p = os.path.join(base_dir, active_w)
                if os.path.isfile(custom_p):
                    return custom_p
        search_order = [
            os.path.join("models", "wav2lip256.pth"),
            os.path.join("models", "wav2lip", "wav2lip256.pth"),
            os.path.join("models", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip.pth"),
            os.path.join("models", "wav2lip", "wav2lip.pth"),
        ]
        for p in search_order:
            if os.path.isfile(p):
                return p
        return os.path.join("models", "wav2lip.pth")

    def load_model(self):
        if not os.path.exists(self.checkpoint_path):
            logger.warning(f"Chưa có {self.checkpoint_path} -> không thể nạp {self.model_name}.")
            self.model = None
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            clean_state = {k.replace("module.", ""): v for k, v in state.items()}
            model = Wav2Lip()
            model.load_state_dict(clean_state, strict=True)
            for p_name, p_val in model.named_parameters():
                if p_val.is_floating_point() and not bool(torch.isfinite(p_val).all()):
                    raise ValueError(f"Tham số '{p_name}' chứa NaN/Inf.")
            self.model = model.to(self.device).eval()
            bn = os.path.basename(self.checkpoint_path).lower()
            is_hd = "256" in bn
            is_gan = "gan" in bn
            variant = "256x256 HD" if is_hd else ("96x96 GAN" if is_gan else "96x96 Standard")
            if is_hd:
                self.img_size = 256
            if not is_gan and not is_hd and self.model_name == "wav2lip":
                logger.info(
                    "Đang dùng models/wav2lip.pth (96x96 Standard). Đặt thêm models/wav2lip_gan.pth để tăng độ nét răng/môi."
                )
            logger.info(
                f"Đã nạp Wav2Lip strict=True ({variant}, pads={self.pads}, mel_step={self.mel_step_size}, unsharp={self.unsharp_strength:.2f}) "
                f"từ {self.checkpoint_path} trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.error(f"Lỗi nạp Wav2Lip strict=True ({self.checkpoint_path}): {exc}")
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
        Chuẩn hóa âm thanh 16kHz mono float32 [-1, 1] (peak ~0.90 nếu có tiếng) và cắt đúng cửa sổ Mel-Spectrogram
        16 bước (80x16, hop=200 => 12.5ms/bước) khớp co-articulation look-ahead gốc của Wav2Lip
        ([t_i - 25ms, t_i + 175ms] quanh khung hình t_i).
        """
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if rms > 1e-4 and peak > 1e-4:
            wav = wav * (0.90 / peak)
        wav = np.clip(wav, -1.0, 1.0)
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
        # Quy ước gốc Wav2Lip: ảnh BGR [0, 1] -> Sigmoid [0, 1] -> BGR uint8 [0, 255]
        sz = int(self.img_size)
        half = sz // 2
        y1, y2, x1, x2 = box
        face = cv2.resize(frame[y1:y2, x1:x2], (sz, sz), interpolation=cv2.INTER_AREA)
        img_masked = face.copy()
        img_masked[half:, :] = 0
        img_in = np.concatenate((img_masked, face), axis=2).astype(np.float32) / 255.0
        img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
        pred = self.model(mel_t, img_t)[0].detach().cpu().numpy()
        return np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)

    @torch.inference_mode()
    def render_muxed_frames(
        self,
        pcm_48k: np.ndarray,
        n_frames: int,
        fps: int = 25,
        offset_frames: int = 0,
        batch_size: int = 4,
        debug_capture: list | None = None,
    ) -> tuple[list[np.ndarray], int]:
        """
        Render toàn bộ clip đồng bộ chuẩn Wav2Lip trên CPU (nhanh, KHÔNG trôi nhịp ở câu dài):
        - Resample PCM 48kHz -> 16kHz mono float32 [-1.0, 1.0] và peak normalize về ~0.90.
        - Tính Mel-spectrogram TOÀN BỘ clip 1 lần: [80, T_mel].
        - Ánh xạ từng khung hình i bằng công thức chuẩn: start_idx = int((i + offset_frames) * 80.0 / fps).
        - Ghép bằng mặt nạ môi đầy biên độ (alpha=1.0 toàn bộ môi, cắt đáy trên viền cằm gốc, GaussianBlur 9, INTER_LANCZOS4, CIE-LAB, Unsharp Mask).
        - Trả về (out_frames, mel_frames).
        """
        if self.model is None:
            return [], 0
        raw = np.asarray(pcm_48k).reshape(-1)
        if raw.size == 0 or n_frames <= 0:
            return [], 0
        if np.issubdtype(raw.dtype, np.integer):
            arr_48 = raw.astype(np.float32) / 32768.0
        else:
            arr_48 = raw.astype(np.float32)
            if np.max(np.abs(arr_48)) > 1.5:
                arr_48 = arr_48 / 32768.0

        n_trim = (len(arr_48) // 3) * 3
        if n_trim >= 3:
            try:
                from scipy.signal import resample_poly as _rp
                pcm_16k = _rp(arr_48[:n_trim], up=1, down=3).astype(np.float32, copy=False)
            except Exception:
                pcm_16k = arr_48[:n_trim].reshape(-1, 3).mean(axis=1).astype(np.float32)
        else:
            pcm_16k = np.zeros(640, dtype=np.float32)

        peak_16k = float(np.max(np.abs(pcm_16k))) if pcm_16k.size else 0.0
        if peak_16k > 1e-4:
            pcm_16k = pcm_16k * (0.90 / peak_16k)
        pcm_16k = np.clip(pcm_16k, -1.0, 1.0)

        mel = w2l_audio.melspectrogram(pcm_16k)
        mel_total = int(mel.shape[1])
        mel_idx_multiplier = 80.0 / float(max(1, fps))
        ms = int(self.mel_step_size)

        bs = max(1, int(batch_size or 4))
        out_frames: list[np.ndarray] = []

        sz = int(self.img_size)
        half = sz // 2
        for start_f in range(0, int(n_frames), bs):
            cnt = min(bs, int(n_frames) - start_f)
            img_batch = []
            mel_batch = []
            meta = []
            for j in range(cnt):
                f_i = start_f + j
                idx, frame = self.next_base_frame()
                box = self._get_wav2lip_box(idx, frame.shape[:2])
                y1, y2, x1, x2 = box
                face = cv2.resize(frame[y1:y2, x1:x2], (sz, sz), interpolation=cv2.INTER_AREA)
                img_masked = face.copy()
                img_masked[half:, :] = 0
                img_in = np.concatenate((img_masked, face), axis=2).astype(np.float32) / 255.0
                img_batch.append(np.transpose(img_in, (2, 0, 1)))

                mel_start = int((f_i + int(offset_frames)) * mel_idx_multiplier)
                mel_end = mel_start + ms
                if mel_start < 0 or mel_end > mel_total:
                    chunk = np.zeros((mel.shape[0], ms), dtype=np.float32)
                    sl = max(0, mel_start)
                    sr = min(mel_total, mel_end)
                    if sr > sl:
                        chunk[:, sl - mel_start : sr - mel_start] = mel[:, sl:sr]
                else:
                    chunk = mel[:, mel_start:mel_end].astype(np.float32, copy=False)
                mel_batch.append(chunk[None, :, :])
                meta.append((f_i, idx, frame, box))

            img_t = torch.from_numpy(np.stack(img_batch, axis=0)).to(self.device)
            mel_t = torch.from_numpy(np.stack(mel_batch, axis=0)).to(self.device)
            preds = self.model(mel_t, img_t).detach().cpu().numpy()

            for j, (f_i, idx, frame, box) in enumerate(meta):
                pred = np.clip(np.transpose(preds[j], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred
                orig_roi_dbg = None
                if debug_capture is not None:
                    y1, y2, x1, x2 = box
                    orig_roi_dbg = frame[y1:y2, x1:x2].copy()
                blended = self._blend_lower_face(
                    frame,
                    pred,
                    box,
                    frame_idx=idx,
                    mouth_center_y_ratio=0.72,
                    mouth_rx_ratio=0.27,
                    mouth_ry_ratio=0.145,
                    top_cut_ratio=0.55,
                    bottom_cut_ratio=0.86,
                    feather_ratio=0.055,
                    unsharp_strength=self.unsharp_strength,
                    detail_unsharp=self.detail_unsharp,
                    suppress_magenta=True,
                    blend_scale=1.0,
                )
                if debug_capture is not None and orig_roi_dbg is not None:
                    y1, y2, x1, x2 = box
                    raw_res = cv2.resize(pred, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)
                    debug_capture.append((f_i, orig_roi_dbg, raw_res, blended[y1:y2, x1:x2].copy()))
                out_frames.append(blended)
        return out_frames, mel_total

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
                    mouth_center_y_ratio=0.72,
                    mouth_rx_ratio=0.27,
                    mouth_ry_ratio=0.145,
                    top_cut_ratio=0.55,
                    bottom_cut_ratio=0.86,
                    feather_ratio=0.055,
                    unsharp_strength=self.unsharp_strength,
                    detail_unsharp=self.detail_unsharp,
                    suppress_magenta=True,
                    blend_scale=alpha,
                )
                continue
            y1, y2, x1, x2 = box
            sz = int(self.img_size)
            face = cv2.resize(frame[y1:y2, x1:x2], (sz, sz), interpolation=cv2.INTER_AREA)
            img_masked = face.copy()
            img_masked[sz // 2 :, :] = 0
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
                    mouth_center_y_ratio=0.72,
                    mouth_rx_ratio=0.27,
                    mouth_ry_ratio=0.145,
                    top_cut_ratio=0.55,
                    bottom_cut_ratio=0.86,
                    feather_ratio=0.055,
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
                mouth_center_y_ratio=0.72,
                mouth_rx_ratio=0.27,
                mouth_ry_ratio=0.145,
                top_cut_ratio=0.55,
                bottom_cut_ratio=0.82,
                feather_ratio=0.055,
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
