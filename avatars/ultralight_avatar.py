import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from config import CONFIG
from registry import AVATAR_REGISTRY
from utils.logger import get_logger

logger = get_logger("UltralightAvatar")


@AVATAR_REGISTRY.register("ultralight")
class UltralightAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 160):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="ultralight", fps=fps, img_size=160)
        ul_cfg = (CONFIG.get("avatar", {}) or {}).get("ultralight", {}) or {}
        self.unsharp_strength = float(ul_cfg.get("unsharp_strength", 0.40))
        self.temporal_smooth = max(0.0, min(0.35, float(ul_cfg.get("temporal_smooth", 0.0))))
        self._in_muxed_sentence: bool = False
        self.coord_mode = "landmark"  # "landmark" (coords.pkl chuẩn Ultralight) | "full_face" (legacy train_ultralight.py)
        self.model = None
        self.audio_feat = None
        self._prev_pred: np.ndarray | None = None
        self.load_model()

    def _detect_coord_mode(self, ckpt_meta: dict | None) -> str:
        """
        Tự động chọn đúng hệ tọa độ crop/paste-back khớp tuyệt đối với checkpoint:
        - Checkpoint chuẩn Ultralight (hoặc train_ultralight bản mới lưu coord_mode='landmark'): dùng coords.pkl (vuông theo landmark).
        - Checkpoint train bằng train_ultralight bản cũ (có key 'epochs' nhưng chưa có 'coord_mode'): dùng coords.json full_face.
        """
        if isinstance(ckpt_meta, dict) and ckpt_meta.get("coord_mode") in ("landmark", "full_face"):
            mode = str(ckpt_meta["coord_mode"])
            if mode == "landmark" and not self.landmark_coords:
                return "full_face"
            return mode
        if isinstance(ckpt_meta, dict) and "epochs" in ckpt_meta and "coord_mode" not in ckpt_meta:
            return "full_face"
        if self.landmark_coords:
            return "landmark"
        return "full_face"

    def load_model(self):
        candidates = [
            os.path.join(self.avatar_dir, "ultralight.pth"),
            os.path.join("models", "ultralight", f"{self.avatar_id}.pth"),
            os.path.join("models", "ultralight", self.avatar_id, "ultralight.pth"),
            os.path.join("models", "ultralight.pth"),
            os.path.join("data", "avatars", "tam", "ultralight.pth"),
        ]
        ckpt_path = next((p for p in candidates if os.path.isfile(p)), None)
        shared_base = os.path.normpath(ckpt_path or "") == os.path.normpath(os.path.join("data", "avatars", "tam", "ultralight.pth")) and self.avatar_id != "tam"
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

            raw_ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            ckpt_meta = raw_ckpt if isinstance(raw_ckpt, dict) else None
            self.coord_mode = self._detect_coord_mode(ckpt_meta)

            state = raw_ckpt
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
            epochs_info = f", epochs={ckpt_meta.get('epochs')}" if isinstance(ckpt_meta, dict) and "epochs" in ckpt_meta else ""
            if isinstance(ckpt_meta, dict) and int(ckpt_meta.get("epochs", 999)) < 30:
                logger.warning(
                    f"Checkpoint {ckpt_path} mới huấn luyện {ckpt_meta.get('epochs')} epoch (loss={ckpt_meta.get('best_loss')}) -> nên train 80-150 epoch trên GPU để miệng nét tối đa."
                )
            if shared_base:
                logger.info(
                    f"[Ultralight] Nhân vật '{self.avatar_id}' chưa có ultralight.pth riêng -> dùng tạm checkpoint nền dùng chung {ckpt_path} (nên train thêm 80-150 epoch riêng cho từng nhân vật trên GPU)."
                )
            logger.info(
                f"Đã nạp Ultralight ({len(state)} tensors, coord_mode={self.coord_mode}{epochs_info}) từ {ckpt_path} trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.warning(f"Không nạp được Ultralight ({exc}) -> dùng đồng bộ miệng nhẹ.")
            self.model = None

    def _get_ultralight_box(self, idx: int, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """Trả về tọa độ (y1, y2, x1, x2) chính xác từng pixel, không méo tỉ lệ khi dùng landmark."""
        H, W = frame_shape
        if self.coord_mode == "landmark" and idx < len(self.landmark_coords):
            x1, y1, x2, y2 = self.landmark_coords[idx]
            x1 = max(0, min(W - 2, int(x1)))
            y1 = max(0, min(H - 2, int(y1)))
            x2 = max(x1 + 2, min(W, int(x2)))
            y2 = max(y1 + 2, min(H, int(y2)))
            if y2 - y1 > 24 and x2 - x1 > 24:
                return self.smooth_box_ema((y1, y2, x1, x2), frame_shape, alpha=0.75)
        # Với legacy full_face giữ đúng vùng crop khi huấn luyện (có pad_b 8% cho tương thích checkpoint cũ)
        base_box = self.get_face_yxyx(idx, frame_shape, add_default_bottom_pad=(self.coord_mode == "full_face"))
        return self.smooth_box_ema(base_box, frame_shape, alpha=0.75)

    @torch.inference_mode()
    def render_muxed_frames(
        self,
        pcm_48k: np.ndarray,
        n_frames: int,
        fps: int = 25,
        offset_samples: int = 0,
        batch_size: int = 2,
    ) -> list[np.ndarray]:
        """
        Tối ưu cực mạnh trên CPU cho Muxed Chunk:
        - Chuyển PCM 48kHz -> 16kHz mono float32 [-1.0, 1.0] 1 lần duy nhất.
        - Chạy HuBERT ĐÚNG 1 LẦN cho cả đoạn âm thanh (nhanh gấp ~10-15x so với gọi từng frame).
        - Chạy UltralightUNet theo lô nhỏ (batch_size=2) và ghép mượt bằng Mouth-Only Elliptical Feather Mask.
        - Giữ nguyên self.index / self._frame_pos / self.direction chạy liên tục qua các câu.
        """
        if self.model is None or self.audio_feat is None:
            return []

        raw = np.asarray(pcm_48k).reshape(-1)
        if raw.size == 0 or n_frames <= 0:
            return []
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
        pcm_16k = np.clip(pcm_16k, -1.0, 1.0)

        # Đệm 200ms im lặng ở 2 đầu để HuBERT có đầy đủ ngữ cảnh cho frame đầu & cuối
        pad_16k = 3200
        padded_16k = np.pad(pcm_16k, (pad_16k, pad_16k), mode="constant")
        feat_all = self.audio_feat.get_hubert_from_16k_speech(padded_16k)
        if isinstance(feat_all, torch.Tensor):
            feat_all = feat_all.detach().cpu().numpy()
        feat_all = np.asarray(feat_all, dtype=np.float32)
        if feat_all.ndim == 3:
            feat_all = feat_all[0]
        if feat_all.ndim != 2 or feat_all.shape[0] == 0:
            return []

        t_total = feat_all.shape[0]
        pad_steps = int(round(pad_16k * 50.0 / 16000.0))  # 10 bước @ 50Hz
        bs = max(1, int(batch_size or 2))
        out_frames: list[np.ndarray] = []

        for start_i in range(0, int(n_frames), bs):
            count = min(bs, int(n_frames) - start_i)
            img_list = []
            aud_list = []
            meta = []
            for j in range(count):
                f_i = start_i + j
                idx, frame = self.next_base_frame()
                box = self._get_ultralight_box(idx, frame.shape[:2])
                y1, y2, x1, x2 = box
                fw, fh = x2 - x1, y2 - y1
                inner_x1 = x1 + int(round(4.0 * fw / 168.0))
                inner_y1 = y1 + int(round(4.0 * fh / 168.0))
                inner_x2 = x1 + int(round(164.0 * fw / 168.0))
                inner_y2 = y1 + int(round(164.0 * fh / 168.0))
                inner_box = (inner_y1, inner_y2, inner_x1, inner_x2)

                center_50 = pad_steps + int(round((f_i + 0.5) * 50.0 / float(fps) + offset_samples * 50.0 / 48000.0))
                left = center_50 - 8
                right = left + 16
                if left < 0 or right > t_total:
                    win = np.zeros((16, feat_all.shape[1]), dtype=np.float32)
                    sl = max(0, left)
                    sr = min(t_total, right)
                    if sr > sl:
                        win[sl - left : sr - left] = feat_all[sl:sr]
                else:
                    win = feat_all[left:right]
                if win.size != 16 * 32 * 32:
                    win = np.zeros((16, 1024), dtype=np.float32)
                aud_list.append(win.reshape(16, 32, 32))

                crop_168 = cv2.resize(frame[y1:y2, x1:x2], (168, 168), interpolation=cv2.INTER_AREA)
                face = crop_168[4:164, 4:164].copy()
                masked = face.copy()
                cv2.rectangle(masked, (5, 5), (154, 149), (0, 0, 0), -1)
                img_in = np.concatenate((face, masked), axis=2).astype(np.float32) / 255.0
                img_list.append(np.transpose(img_in, (2, 0, 1)))
                meta.append((idx, frame, inner_box))

            img_t = torch.from_numpy(np.stack(img_list, axis=0)).to(self.device)
            aud_t = torch.from_numpy(np.stack(aud_list, axis=0)).to(self.device)
            preds = self.model(img_t, aud_t).detach().cpu().numpy()

            for j, (idx, frame, inner_box) in enumerate(meta):
                pred = np.clip(np.transpose(preds[j], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred
                if self.coord_mode == "landmark":
                    blended = self._blend_lower_face(
                        frame,
                        pred,
                        inner_box,
                        frame_idx=idx,
                        mouth_center_y_ratio=0.50,
                        mouth_rx_ratio=0.33,
                        mouth_ry_ratio=0.28,
                        top_cut_ratio=0.08,
                        feather_ratio=0.075,
                        unsharp_strength=self.unsharp_strength,
                        suppress_magenta=False,
                        blend_scale=1.0,
                    )
                else:
                    blended = self._blend_lower_face(
                        frame,
                        pred,
                        inner_box,
                        frame_idx=idx,
                        mouth_center_y_ratio=0.77,
                        mouth_rx_ratio=0.25,
                        mouth_ry_ratio=0.145,
                        top_cut_ratio=0.58,
                        feather_ratio=0.065,
                        unsharp_strength=self.unsharp_strength,
                        suppress_magenta=False,
                        blend_scale=1.0,
                    )
                out_frames.append(blended)
        return out_frames

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None or self.audio_feat is None:
            return self._audio_reactive_mouth(frame, idx, rms)

        speaking, alpha = self._step_speech_state(rms, force_lip)
        if alpha <= 0.01 and not getattr(self, "_in_muxed_sentence", False):
            self._prev_pred = None
            return frame if self._building_idle else self.next_idle_frame()

        try:
            box = self._get_ultralight_box(idx, frame.shape[:2])
            y1, y2, x1, x2 = box
            fw, fh = x2 - x1, y2 - y1
            inner_x1 = x1 + int(round(4.0 * fw / 168.0))
            inner_y1 = y1 + int(round(4.0 * fh / 168.0))
            inner_x2 = x1 + int(round(164.0 * fw / 168.0))
            inner_y2 = y1 + int(round(164.0 * fh / 168.0))
            inner_box = (inner_y1, inner_y2, inner_x1, inner_x2)

            if not speaking and self._last_fade_pred is not None:
                pred = self._last_fade_pred
            else:
                # audio_16k dài 400ms đối xứng quanh t_target -> HuBERT 50Hz trả về ~19 khung.
                # Cắt đúng 16 khung ở CHÍNH GIỮA ([t_target - 160ms, t_target + 160ms]) khớp 100% lúc huấn luyện!
                feat = self.audio_feat.get_hubert_from_16k_speech(self.audio_16k)
                if isinstance(feat, torch.Tensor):
                    feat = feat.detach().cpu().numpy()
                feat = np.asarray(feat, dtype=np.float32)
                if feat.ndim == 3:
                    feat = feat[0]
                if feat.ndim != 2 or feat.shape[0] == 0:
                    return self._audio_reactive_mouth(frame, idx, rms)

                if feat.shape[0] >= 16:
                    start = (feat.shape[0] - 16) // 2
                    win = feat[start : start + 16]
                else:
                    pad_total = 16 - feat.shape[0]
                    pad_l = pad_total // 2
                    pad_r = pad_total - pad_l
                    win = np.pad(feat, ((pad_l, pad_r), (0, 0)))

                if win.size != 16 * 32 * 32:
                    return self._audio_reactive_mouth(frame, idx, rms)
                a_win = win.reshape(1, 16, 32, 32)

                # Cắt 168x168 -> lấy lõi 160x160 [4:164, 4:164] đưa vào UNet
                crop_168 = cv2.resize(frame[y1:y2, x1:x2], (168, 168), interpolation=cv2.INTER_AREA)
                face = crop_168[4:164, 4:164].copy()
                masked = face.copy()
                cv2.rectangle(masked, (5, 5), (154, 149), (0, 0, 0), -1)

                img_in = np.concatenate((face, masked), axis=2).astype(np.float32) / 255.0
                img_t = torch.from_numpy(np.transpose(img_in, (2, 0, 1))).unsqueeze(0).to(self.device)
                aud_t = torch.from_numpy(a_win).to(self.device)

                pred = self.model(img_t, aud_t)[0].detach().cpu().numpy()
                pred = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)

                # Không mặc định pha trộn khung trước (tránh ghosting/mờ răng khi nói nhanh)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred

            if self.coord_mode == "landmark":
                # Hộp landmark bắt đầu từ chóp mũi (lms[52]) xuống cằm -> miệng nằm đúng vùng giữa (y ≈ 0.48)
                return self._blend_lower_face(
                    frame,
                    pred,
                    inner_box,
                    frame_idx=idx,
                    mouth_center_y_ratio=0.50,
                    mouth_rx_ratio=0.33,
                    mouth_ry_ratio=0.28,
                    top_cut_ratio=0.08,
                    feather_ratio=0.075,
                    unsharp_strength=self.unsharp_strength,
                    suppress_magenta=False,
                    blend_scale=alpha,
                )

            return self._blend_lower_face(
                frame,
                pred,
                inner_box,
                frame_idx=idx,
                mouth_center_y_ratio=0.77,
                mouth_rx_ratio=0.25,
                mouth_ry_ratio=0.145,
                top_cut_ratio=0.58,
                feather_ratio=0.065,
                unsharp_strength=self.unsharp_strength,
                suppress_magenta=False,
                blend_scale=alpha,
            )
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Ultralight -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
