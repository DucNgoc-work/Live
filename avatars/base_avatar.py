from abc import ABC, abstractmethod
import glob
import json
import os
import pickle
import cv2
import numpy as np
from utils.device import get_device
from utils.logger import get_logger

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
        self.avatar_dir = os.path.join("data", "avatars", avatar_id)
        self.source_video = video_path or os.path.join(self.avatar_dir, "source.mp4")
        self.video_path = self.source_video
        self.frames_dir = os.path.join(self.avatar_dir, "frames")

        self.frames: list[np.ndarray] = []
        self.coords: list[list[int]] = []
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
        H, W = frame_shape
        if idx < len(self.coords) and self.coords[idx] and len(self.coords[idx]) == 4:
            a, b, c, d = [int(v) for v in self.coords[idx]]
            x1, y1, x2, y2 = a, b, a + c, b + d
            if x2 > W + 4 or y2 > H + 4 or c <= 20 or d <= 20:
                y1, y2, x1, x2 = a, b, c, d
            pad_b = int((y2 - y1) * 0.08)
            y1 = max(0, y1)
            y2 = min(H, y2 + pad_b)
            x1 = max(0, x1)
            x2 = min(W, x2)
            if y2 - y1 > 24 and x2 - x1 > 24:
                return y1, y2, x1, x2
        return int(H * 0.15), int(H * 0.78), int(W * 0.25), int(W * 0.75)

    def update_audio_48k(self, audio_window_48k: np.ndarray | None) -> float:
        if audio_window_48k is None or len(audio_window_48k) == 0:
            self.audio_16k[:] = 0.0
            return 0.0
        arr = np.asarray(audio_window_48k, dtype=np.float32).reshape(-1)
        if np.max(np.abs(arr)) > 1.5:
            arr = arr / 32768.0
        n = (len(arr) // 3) * 3
        pcm_16k = arr[:n].reshape(-1, 3).mean(axis=1) if n >= 3 else np.zeros(320, dtype=np.float32)
        if len(pcm_16k) >= len(self.audio_16k):
            self.audio_16k = pcm_16k[-len(self.audio_16k):].astype(np.float32)
        else:
            self.audio_16k = np.concatenate([self.audio_16k[len(pcm_16k):], pcm_16k]).astype(np.float32)
        tail = self.audio_16k[-960:]
        return float(np.sqrt(np.mean(tail ** 2)))

    def _blend_lower_face(self, frame: np.ndarray, pred_face: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        y1, y2, x1, x2 = box
        fh, fw = y2 - y1, x2 - x1
        roi = frame[y1:y2, x1:x2]
        resized = cv2.resize(pred_face, (fw, fh), interpolation=cv2.INTER_LANCZOS4)

        try:
            roi_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
            res_lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
            y_half = int(fh * 0.50)
            for c in range(3):
                r_m = roi_lab[y_half:, :, c].mean()
                r_s = roi_lab[y_half:, :, c].std() + 1e-5
                p_m = res_lab[y_half:, :, c].mean()
                p_s = res_lab[y_half:, :, c].std() + 1e-5
                res_lab[:, :, c] = (res_lab[:, :, c] - p_m) * np.clip(r_s / p_s, 0.88, 1.15) + r_m
            resized = cv2.cvtColor(np.clip(res_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        except Exception:
            pass

        blur1 = cv2.GaussianBlur(resized, (0, 0), 1.0)
        sharp = cv2.addWeighted(resized, 1.55, blur1, -0.55, 0)
        blur2 = cv2.GaussianBlur(sharp, (0, 0), 2.0)
        sharp = cv2.addWeighted(sharp, 1.18, blur2, -0.18, 0)

        # Mặt nạ elip ôm trọn 2 khóe miệng + chuyển động cằm (bảo vệ mũi và 2 má nét gốc)
        mask = np.zeros((fh, fw), dtype=np.float32)
        cx, cy = int(fw * 0.50), int(fh * 0.76)
        ax, ay = max(4, int(fw * 0.36)), max(4, int(fh * 0.21))
        cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
        mask[:int(fh * 0.53), :] = 0.0
        k = max(5, (min(fh, fw) // 9) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]

        blended = sharp.astype(np.float32) * mask + roi.astype(np.float32) * (1.0 - mask)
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

    def load_model(self):
        pass

    @abstractmethod
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        pass

    def render_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        return self.get_frame(audio_chunk)

    def next_frame(self) -> np.ndarray:
        return self.get_frame(None)
