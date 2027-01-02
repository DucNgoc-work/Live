import json
import os
import time
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar, shared_lip_nets
from avatars.face_landmarks import smooth_zero_phase
from avatars.ultralight.core import (
    CONTEXT, HUBERT_DIR, HUBERT_FPS, MIN_AUDIO_RESPONSE, audio_response, avatar_weight_path, crop_face, faces_to_tensor,
    find_weight, hubert_window, inner_box, load_ultralight_checkpoint, mask_mouth, sentence_hubert,
)
from config import CONFIG
from registry import AVATAR_REGISTRY
from utils.audio import level_speech, to_float16k
from utils.device import run_split_on_oom
from utils.face_enhancer import log_model
from utils.logger import get_logger

logger = get_logger("UltralightAvatar")


@AVATAR_REGISTRY.register("ultralight")
class UltralightAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 160):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="ultralight", fps=fps, img_size=160)
        ul_cfg = (CONFIG.get("avatar", {}) or {}).get("ultralight", {}) or {}
        self.unsharp_strength = float(self.profile["sharpen_amount"])
        self.temporal_smooth = max(0.0, min(0.35, float(ul_cfg.get("temporal_smooth", 0.0))))
        self._in_muxed_sentence: bool = False
        self.last_timing: dict[str, float] = {}
        self.audio_response = -1.0
        self.last_hubert: dict = {}
        self.coord_mode = "landmark"  # "landmark" (coords_ultralight.json) | "full_face" (legacy train_ultralight.py)
        self.model = None
        self.audio_feat = None
        self._prev_pred: np.ndarray | None = None
        self._quiet_feat: np.ndarray | None = None
        self._shut_face: np.ndarray | None = None
        if self.landmark_coords:  # làm mượt không trễ pha thay cho EMA một chiều lúc chạy
            self.landmark_coords = [tuple(int(round(v)) for v in row) for row in smooth_zero_phase(np.asarray(self.landmark_coords), 7)]
        self.load_model()

    def _detect_coord_mode(self, ckpt_meta: dict | None) -> str:
        """
        Tự động chọn đúng hệ tọa độ crop/paste-back khớp tuyệt đối với checkpoint:
        - Checkpoint chuẩn Ultralight (hoặc train_ultralight bản mới lưu coord_mode='landmark'): dùng coords_ultralight.json (vuông theo landmark).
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
        ckpt_path = str(find_weight(self.avatar_id) or "")
        self.checkpoint_path = ckpt_path
        hubert_dir = str(HUBERT_DIR)
        if not ckpt_path:
            logger.warning(
                f"[missing_weights] '{self.avatar_id}' chưa có trọng số Ultralight riêng ({avatar_weight_path(self.avatar_id)}) "
                f"-> python scripts/train_ultralight.py --avatar_id {self.avatar_id} --bootstrap-from-musetalk"
            )
            return

        if not os.path.isdir(hubert_dir):
            logger.warning(
                f"Ultralight thiếu thư mục HuBERT ({hubert_dir}) -> không thể nạp Ultralight."
            )
            return

        try:
            from avatars.ultralight.audio2feature import Audio2Feature

            self.model, ckpt_meta = load_ultralight_checkpoint(ckpt_path, device=self.device, avatar_id=self.avatar_id)
            self.coord_mode = self._detect_coord_mode(ckpt_meta)
            # Chỉ xoay thẳng mặt khi trọng số được huấn luyện trên mặt đã xoay thẳng, nếu không miệng vẽ ra còn xiên hơn
            self.affine_align = self.affine_align and bool((ckpt_meta or {}).get("upright"))
            # HuBERT nặng 1.2 GB và giống nhau cho mọi nhân vật nên dùng chung; UNet của từng người chỉ vài chục MB
            self.audio_feat = shared_lip_nets(("ultralight", "hubert", self.device), lambda: Audio2Feature(model_path=hubert_dir))
            log_model(ckpt_path, int(self.img_size), self.device)
            self.audio_response = self._measure_audio_response()
            try:  # để /api/models/status báo được mà không phải nạp model
                with open(f"{ckpt_path}.audio.json", "w", encoding="utf-8") as f:
                    json.dump({"audio_response": round(self.audio_response, 4), "mtime": int(os.path.getmtime(ckpt_path))}, f)
            except OSError as exc:
                logger.warning(f"Không ghi được {ckpt_path}.audio.json: {exc}")
            if 0.0 <= self.audio_response < MIN_AUDIO_RESPONSE:
                logger.warning(
                    f"{ckpt_path} gần như không phản ứng với âm thanh (audio_response={self.audio_response:.3f}): miệng chép theo ảnh nền "
                    "nên không khớp lời nói, chỉnh offset không có tác dụng. Cần huấn luyện lại."
                )
            logger.info(
                f"Đã nạp Ultralight (coord_mode={self.coord_mode}, epochs={ckpt_meta.get('epochs')}, "
                f"source_type={ckpt_meta.get('source_type', 'không rõ')}, audio_response={self.audio_response:.3f})"
            )
        except Exception as exc:
            logger.warning(f"Không nạp được Ultralight ({exc}) ")
            self.model = None

    @torch.inference_mode()
    def _measure_audio_response(self) -> float:
        """Xem core.audio_response. Dùng tiếng ồn có nhịp như lời nói, lấy đặc trưng ở 8 thời điểm khác nhau."""
        n = len(self.frames)
        if n < 8:
            return -1.0
        faces = []
        for idx in np.linspace(0, n - 1, 8).astype(int):
            frame = self.frames[int(idx)]
            faces.append(self._upright_face(frame, self._get_ultralight_box(int(idx), frame.shape[:2]), int(idx)))
        self._ema_box = None
        t = np.arange(16000 * 3) / 16000.0
        speech = np.random.default_rng(0).normal(0, 0.1, t.size) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
        feat, pad = sentence_hubert(self.audio_feat, speech)
        wins = np.stack([hubert_window(feat, pad, 4 + 8 * k) for k in range(8)])
        return audio_response(self.model, faces_to_tensor(np.stack(faces), self.device), torch.from_numpy(wins).to(self.device))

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
                return y1, y2, x1, x2
        # Với legacy full_face giữ đúng vùng crop khi huấn luyện (có pad_b 8% cho tương thích checkpoint cũ)
        base_box = self.get_face_yxyx(idx, frame_shape, add_default_bottom_pad=(self.coord_mode == "full_face"))
        return self.smooth_box_ema(base_box, frame_shape, alpha=0.75)

    def _upright_face(self, frame: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Ô 160x160 như lúc huấn luyện, xoay thẳng theo góc nghiêng đầu."""
        face = self.upright_crop(frame, box, idx)
        return crop_face(face, (0, face.shape[0], 0, face.shape[1]))

    def _reference_face(self, face: np.ndarray, closed: float) -> np.ndarray:
        """Ảnh tham chiếu: chính khung đang vẽ, trong khoảng lặng chuyển dần sang khung khép môi."""
        shut = self.closed_reference() if closed > 0.0 else None
        if shut is None:
            return face
        if self._shut_face is None:
            img = self.frames[shut]
            self._shut_face = self._upright_face(img, self._get_ultralight_box(shut, img.shape[:2]), shut)
        return cv2.addWeighted(face, 1.0 - closed, self._shut_face, closed, 0)

    def _silent_feature(self) -> np.ndarray:
        """Cửa sổ HuBERT [16, 32, 32] của một đoạn im lặng, để đưa miệng về khép trong các khoảng nghỉ."""
        if self._quiet_feat is None:
            saved = os.path.join(os.path.dirname(self.checkpoint_path), "quiet.npy")  # cửa sổ lặng thật trong tập huấn luyện
            if os.path.isfile(saved):
                self._quiet_feat = np.load(saved).astype(np.float32)
                return self._quiet_feat
            feat, pad = sentence_hubert(self.audio_feat, np.zeros(16000, np.float32))
            self._quiet_feat = hubert_window(feat, pad, 12)
        return self._quiet_feat

    def _paste(self, frame: np.ndarray, pred: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Dán vùng miệng bằng đúng phần hậu xử lý và model làm nét của Wav2Lip."""
        if self.coord_mode == "landmark":
            # Hộp landmark bắt đầu từ chóp mũi (lms[52]) xuống cằm, miệng nằm ở giữa hộp
            shape = dict(mouth_center_y_ratio=0.50, mouth_rx_ratio=0.33, mouth_ry_ratio=0.28, top_cut_ratio=0.08, feather_ratio=0.075)
        else:
            shape = dict(mouth_center_y_ratio=0.77, mouth_rx_ratio=0.25, mouth_ry_ratio=0.145, top_cut_ratio=0.58, feather_ratio=0.065)
        return self._blend_lower_face(
            frame,
            self.tilt_back(pred, box, idx),
            box,
            frame_idx=idx,
            unsharp_strength=self.unsharp_strength,
            suppress_magenta=True,
            enhance_box=self.get_face_yxyx(idx, frame.shape[:2], add_default_bottom_pad=False),
            enhance_roll=self.roll_deg(idx),
            **shape,
        )

    @torch.inference_mode()
    def render_muxed_frames(
        self,
        pcm_48k: np.ndarray,
        n_frames: int,
        fps: int = 25,
        offset_samples: int = 0,
        batch_size: int = 2,
        sample_rate: int = 48000,
        should_stop=None,
    ) -> list[np.ndarray]:
        """
        Dựng cả câu một lượt:
        - Chuyển PCM (sample_rate) -> 16kHz mono float32 [-1.0, 1.0] 1 lần duy nhất.
        - Chạy HuBERT ĐÚNG 1 LẦN cho cả đoạn âm thanh (nhanh gấp ~10-15x so với gọi từng frame).
        - Chạy UltralightUNet theo lô batch_size và ghép mượt bằng Mouth-Only Elliptical Feather Mask.
        - offset_samples luôn tính theo thang 48 kHz, không phụ thuộc sample_rate.
        """
        if self.model is None or self.audio_feat is None:
            return []

        raw = np.asarray(pcm_48k).reshape(-1)
        if raw.size == 0 or n_frames <= 0:
            return []
        pcm_16k = to_float16k(raw, sample_rate)
        if pcm_16k.size < 640:
            pcm_16k = np.pad(pcm_16k, (0, 640 - pcm_16k.size))

        feat_all, pad_steps = sentence_hubert(self.audio_feat, level_speech(pcm_16k))
        self.last_hubert = {
            "hubert_len": len(feat_all) - 2 * pad_steps,
            "hubert_fps": (len(feat_all) - 2 * pad_steps) * 16000.0 / pcm_16k.size,
            "window_pad": f"{CONTEXT}+{CONTEXT}",
        }
        bs = max(1, int(batch_size or 2))
        out_frames: list[np.ndarray] = []
        quiet = self._silent_feature()
        shift = int(round(offset_samples / 1920.0))
        closed = self.silence_weights(raw, sample_rate, int(n_frames) + abs(shift), fps)

        infer_s = blend_s = 0.0
        for start_i in range(0, int(n_frames), bs):
            if should_stop is not None and should_stop():
                raise TimeoutError("Quá thời gian cho phép khi suy luận khẩu hình.")
            t_prep = time.perf_counter()
            count = min(bs, int(n_frames) - start_i)
            faces, refs, wins, meta = [], [], [], []
            for f_i in range(start_i, start_i + count):
                idx, frame = self.next_base_frame()
                box = self._get_ultralight_box(idx, frame.shape[:2])
                faces.append(self._upright_face(frame, box, idx))
                c = float(closed[max(0, f_i + shift)])
                refs.append(self._reference_face(faces[-1], c))
                wins.append(((1.0 - c) * hubert_window(feat_all, pad_steps, f_i, fps, offset_samples * HUBERT_FPS / 48000.0) + c * quiet).astype(np.float32))
                meta.append((idx, frame, inner_box(box)))
            face_t = faces_to_tensor(np.stack(faces), self.device)
            img_t = torch.cat([faces_to_tensor(np.stack(refs), self.device), mask_mouth(face_t)], 1)
            aud_t = torch.from_numpy(np.stack(wins)).to(self.device)
            t_inf = time.perf_counter()
            preds = run_split_on_oom(lambda i, a: self.model(i, a).float().cpu().numpy(), img_t, aud_t)
            t_blend = time.perf_counter()
            infer_s += t_blend - t_inf
            blend_s += t_inf - t_prep

            for j, (idx, frame, paste_box) in enumerate(meta):
                pred = np.clip(np.transpose(preds[j], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                blended = self._paste(frame, pred, paste_box, idx)
                out_frames.append(blended)
            blend_s += time.perf_counter() - t_blend
        self.last_timing = {"inference_s": infer_s, "blend_s": blend_s}
        return out_frames

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        self.update_audio_48k(audio_chunk)

        if self.model is None or self.audio_feat is None:
            return frame

        if audio_chunk is None:  # không trong lượt nói
            self._prev_pred = None
            return frame

        try:
            box = self._get_ultralight_box(idx, frame.shape[:2])
            paste_box = inner_box(box)

            # audio_16k dài 400ms đối xứng quanh t_target -> HuBERT 50Hz trả về ~19 khung.
            # Cắt đúng 16 khung ở CHÍNH GIỮA ([t_target - 160ms, t_target + 160ms]) khớp 100% lúc huấn luyện!
            feat = self.audio_feat.get_hubert_from_16k_speech(level_speech(self.audio_16k))
            if isinstance(feat, torch.Tensor):
                feat = feat.detach().cpu().numpy()
            feat = np.asarray(feat, dtype=np.float32)
            if feat.ndim == 3:
                feat = feat[0]
            if feat.ndim != 2 or feat.shape[0] == 0:
                return frame

            if feat.shape[0] >= 16:
                start = (feat.shape[0] - 16) // 2
                win = feat[start : start + 16]
            else:
                pad_total = 16 - feat.shape[0]
                pad_l = pad_total // 2
                pad_r = pad_total - pad_l
                win = np.pad(feat, ((pad_l, pad_r), (0, 0)))

            if win.size != 16 * 32 * 32:
                return frame
            a_win = win.reshape(1, 16, 32, 32)

            face_t = faces_to_tensor(self._upright_face(frame, box, idx)[None], self.device)
            img_t = torch.cat([face_t, mask_mouth(face_t)], 1)
            aud_t = torch.from_numpy(a_win).to(self.device)

            pred = self.model(img_t, aud_t)[0].detach().cpu().numpy()
            pred = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)

            # Không mặc định pha trộn khung trước (tránh ghosting/mờ răng khi nói nhanh)
            if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
            self._prev_pred = pred.copy()

            return self._paste(frame, pred, paste_box, idx)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Ultralight, giữ khung gốc: {exc}")
            return frame
