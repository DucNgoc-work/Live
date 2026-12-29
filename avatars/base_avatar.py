from abc import ABC, abstractmethod
import glob
import json
import os
import pickle
import cv2
import numpy as np
from avatars.face_enhancer import FaceEnhancer
from utils.avatar_prep import compute_face_yxyx, coords_sha1
from utils.device import get_device
from utils.logger import get_logger

try:
    from config import CONFIG
except Exception:
    CONFIG = {}

logger = get_logger("BaseAvatar")


class BaseAvatar(ABC):
    def __init__(
        self,
        avatar_id: str = "chinh",
        video_path: str | None = None,
        model_name: str = "wav2lip",
        fps: int = 25,
        img_size: int = 256,
    ):
        self.avatar_id = avatar_id
        self.model_name = model_name
        self.fps = fps
        self.img_size = img_size
        self.device = get_device()
        avatar_cfg = CONFIG.get("avatar", {}) if isinstance(CONFIG, dict) else {}
        self.face_enhancer = FaceEnhancer(
            device=self.device,
            mode=str(avatar_cfg.get("face_enhance", "auto")),
            weight=float(avatar_cfg.get("face_enhance_weight", 0.65)),
        )
        self.avatar_dir = os.path.join("data", "avatars", avatar_id)
        self.source_video = video_path or os.path.join(self.avatar_dir, "source.mp4")
        self.video_path = self.source_video
        self.frames_dir = os.path.join(self.avatar_dir, "frames")

        self.frames: list[np.ndarray] = []
        self.coords: list[list[int]] = []
        self.blend_masks: np.ndarray | None = None
        self.index = 0
        self.direction = 1
        self._err_logged = False
        self.audio_16k = np.zeros(6400, dtype=np.float32)
        self._load_media()

    def has_source_video(self) -> bool:
        return bool(self.source_video and os.path.exists(self.source_video))

    def _collect_images(self, folder: str) -> list[str]:
        if not os.path.isdir(folder):
            return []
        paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths.extend(glob.glob(os.path.join(folder, ext)))
        return sorted(paths)

    def _load_media(self):
        img_paths = self._collect_images(self.frames_dir)
        source_dir = self.frames_dir
        if not img_paths:
            full_imgs_dir = os.path.join(self.avatar_dir, "full_imgs")
            img_paths = self._collect_images(full_imgs_dir)
            source_dir = full_imgs_dir

        if img_paths:
            for p in img_paths:
                img = cv2.imread(p)
                if img is not None:
                    self.frames.append(img)
            logger.info(f"[{self.model_name}] Nạp {len(self.frames)} khung hình từ {source_dir}")
        elif self.has_source_video():
            cap = cv2.VideoCapture(self.source_video)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                self.frames.append(frame)
            cap.release()
            logger.info(f"[{self.model_name}] Nạp {len(self.frames)} khung hình từ {self.source_video}")

        if not self.frames:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, f"Thieu video: {self.avatar_id}", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            self.frames = [blank]

        coords_path = os.path.join(self.avatar_dir, "coords.json")
        coords_pkl_path = os.path.join(self.avatar_dir, "coords.pkl")
        if os.path.exists(coords_path):
            try:
                with open(coords_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.coords = data
            except Exception as exc:
                logger.warning(f"Không đọc được {coords_path}: {exc}")
        elif os.path.exists(coords_pkl_path):
            try:
                with open(coords_pkl_path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, list):
                    converted = []
                    for item in data:
                        if isinstance(item, (list, tuple)) and len(item) == 4:
                            x1, y1, x2, y2 = [int(v) for v in item]
                            converted.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
                    self.coords = converted
            except Exception as exc:
                logger.warning(f"Không đọc được {coords_pkl_path}: {exc}")

        masks_path = os.path.join(self.avatar_dir, "blend_masks.npz")
        if os.path.isfile(masks_path):
            try:
                mz = np.load(masks_path, allow_pickle=False)
                masks_arr = mz["masks"]
                stored_sha = str(mz["coords_sha1"].item()) if "coords_sha1" in mz else ""
                cur_sha = coords_sha1(self.coords)
                if (
                    masks_arr.ndim == 3
                    and masks_arr.shape[0] == len(self.frames)
                    and (not stored_sha or not cur_sha or stored_sha == cur_sha)
                ):
                    self.blend_masks = masks_arr
                    logger.info(
                        f"[{self.model_name}] Nạp {masks_arr.shape[0]} mặt nạ hòa trộn từ {masks_path}"
                    )
                else:
                    logger.warning(
                        f"[{self.model_name}] Bỏ qua {masks_path} (lệch số khung hoặc coords_sha1)."
                    )
            except Exception as exc:
                logger.warning(f"Không đọc được {masks_path}: {exc}")

    def reserve_frame_sequence(self, count: int) -> list[int]:
        """Sinh trước dãy chỉ số khung nền ping-pong tiếp nối liên tục từ self.index / self.direction."""
        n_total = max(0, int(count))
        indices: list[int] = []
        n_frames = len(self.frames)
        for _ in range(n_total):
            idx = self.index
            indices.append(idx)
            if n_frames > 1:
                self.index += self.direction
                if self.index >= n_frames - 1:
                    self.index = n_frames - 1
                    self.direction = -1
                elif self.index <= 0:
                    self.index = 0
                    self.direction = 1
        return indices

    def next_base_frame(self) -> tuple[int, np.ndarray]:
        idx = self.index
        frame = self.frames[idx].copy()
        if len(self.frames) > 1:
            self.index += self.direction
            if self.index >= len(self.frames) - 1:
                self.index = len(self.frames) - 1
                self.direction = -1
            elif self.index <= 0:
                self.index = 0
                self.direction = 1
        return idx, frame

    def get_face_yxyx(self, idx: int, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        coord = self.coords[idx] if (idx < len(self.coords) and self.coords[idx]) else None
        return compute_face_yxyx(coord, frame_shape)

    def update_audio_48k(self, audio_window_48k: np.ndarray | None) -> float:
        if audio_window_48k is None or len(audio_window_48k) == 0:
            self.audio_16k[:] = 0.0
            return 0.0
        arr = np.asarray(audio_window_48k, dtype=np.float32).reshape(-1)
        if np.max(np.abs(arr)) > 1.5:
            arr = arr / 32768.0
        n = (len(arr) // 3) * 3
        pcm_16k = arr[:n].reshape(-1, 3).mean(axis=1) if n >= 3 else np.zeros(0, dtype=np.float32)
        if len(pcm_16k) == 0:
            self.audio_16k[:] = 0.0
            return 0.0
        if len(pcm_16k) >= len(self.audio_16k):
            self.audio_16k = pcm_16k[-len(self.audio_16k):].astype(np.float32)
        else:
            self.audio_16k = np.concatenate([self.audio_16k[len(pcm_16k):], pcm_16k]).astype(np.float32)
        # Cửa sổ 400ms căn giữa tại t=300ms ([t-300ms, t+100ms]) -> đo RMS đúng 40ms quanh t ([280ms..320ms])
        if len(self.audio_16k) == 6400:
            center_slice = self.audio_16k[4480:5120]
        else:
            center_slice = self.audio_16k[-640:]
        return float(np.sqrt(np.mean(center_slice ** 2)))

    def _blend_lower_face(
        self,
        frame: np.ndarray,
        pred_face: np.ndarray,
        box: tuple[int, int, int, int],
        frame_idx: int | None = None,
        blend_alpha: float = 1.0,
    ) -> np.ndarray:
        alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        if alpha <= 0.001:
            return frame

        y1, y2, x1, x2 = box
        fh, fw = y2 - y1, x2 - x1
        roi = frame[y1:y2, x1:x2]

        # Optional GPU neural enhancement (GFPGAN/CodeFormer) when available
        if getattr(self, "face_enhancer", None) is not None and self.face_enhancer.is_neural:
            pred_face = self.face_enhancer.enhance(pred_face)

        ph, pw = pred_face.shape[:2]
        is_low_res = min(ph, pw) <= 128
        if is_low_res:
            # Suppress 96x96 transposed-conv checkerboard at source scale while preserving lip edges
            pred_src = cv2.resize(pred_face, (160, 160), interpolation=cv2.INTER_LANCZOS4)
            pred_src = cv2.bilateralFilter(pred_src, d=5, sigmaColor=22, sigmaSpace=5)
        else:
            pred_src = pred_face

        up = cv2.resize(pred_src, (fw, fh), interpolation=cv2.INTER_LANCZOS4)

        # Gentle unsharp mask focused ONLY on inner lip/teeth region
        blur = cv2.GaussianBlur(up, (0, 0), 1.0 if not is_low_res else 1.1)
        if is_low_res:
            sharp_full = cv2.addWeighted(up, 1.30, blur, -0.30, 0)
        else:
            sharp_full = cv2.addWeighted(up, 1.15, blur, -0.15, 0)

        lip_mask = np.zeros((fh, fw), dtype=np.float32)
        cx, cy = int(fw * 0.50), int(fh * 0.76)
        cv2.ellipse(lip_mask, (cx, int(fh * 0.75)), (max(4, int(fw * 0.22)), max(4, int(fh * 0.10))), 0, 0, 360, 1.0, -1)
        k_lip = max(9, (min(fh, fw) // 10) | 1)
        lip_mask = cv2.GaussianBlur(lip_mask, (k_lip, k_lip), 0)[..., None]
        base = sharp_full.astype(np.float32) * lip_mask + up.astype(np.float32) * (1.0 - lip_mask)

        # Spatially-varying smooth illumination/color match with surrounding skin (fast low-freq pyramid)
        roi_f = roi.astype(np.float32)
        ds_w, ds_h = max(8, min(48, fw // 6)), max(8, min(48, fh // 6))
        roi_s = cv2.GaussianBlur(cv2.resize(roi_f, (ds_w, ds_h), interpolation=cv2.INTER_AREA), (9, 9), 0)
        base_s = cv2.GaussianBlur(cv2.resize(base, (ds_w, ds_h), interpolation=cv2.INTER_AREA), (9, 9), 0)
        roi_low = cv2.resize(roi_s, (fw, fh), interpolation=cv2.INTER_LINEAR)
        base_low = cv2.resize(base_s, (fw, fh), interpolation=cv2.INTER_LINEAR)
        col_w = 0.82 - 0.37 * lip_mask
        matched = np.clip(base + col_w * (roi_low - base_low), 0.0, 255.0)

        # Sử dụng blend_masks.npz đã tính sẵn nếu có, fallback elip mượt
        if (
            self.blend_masks is not None
            and frame_idx is not None
            and 0 <= frame_idx < self.blend_masks.shape[0]
        ):
            m256 = self.blend_masks[frame_idx]
            mask = cv2.resize(m256, (fw, fh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            mask = mask[..., None]
        else:
            mask = np.zeros((fh, fw), dtype=np.float32)
            ax, ay = max(4, int(fw * 0.28)), max(4, int(fh * 0.175))
            cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
            mask[:int(fh * 0.56), :] = 0.0
            k_m = max(13, (min(fh, fw) // 7) | 1)
            mask = cv2.GaussianBlur(mask, (k_m, k_m), 0)[..., None]

        if alpha < 0.999:
            mask = mask * alpha

        blended = matched * mask + roi_f * (1.0 - mask)
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame

    def _audio_reactive_mouth(self, frame: np.ndarray, idx: int, rms: float) -> np.ndarray:
        level = min(1.0, rms * 8.0)
        if level < 0.06:
            return frame
        y1, y2, x1, x2 = self.get_face_yxyx(idx, frame.shape[:2])
        fh, fw = y2 - y1, x2 - x1
        my1 = max(0, int(y1 + fh * 0.65))
        my2 = min(frame.shape[0], int(y1 + fh * 0.90))
        mx1 = max(0, int(x1 + fw * 0.22))
        mx2 = min(frame.shape[1], int(x1 + fw * 0.78))
        shift = int(level * max(2, fh * 0.035))
        if shift > 0 and my2 + shift < frame.shape[0] and mx2 > mx1:
            roi = frame[my1:my2, mx1:mx2]
            frame[my1:my2 + shift, mx1:mx2] = cv2.resize(roi, (mx2 - mx1, (my2 - my1) + shift))
        return frame

    def reset_state(self):
        self.audio_16k[:] = 0.0

    def load_model(self):
        pass

    @abstractmethod
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        pass

    def render_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        return self.get_frame(audio_chunk)

    def next_frame(self) -> np.ndarray:
        return self.get_frame(None)
