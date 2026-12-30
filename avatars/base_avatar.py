from abc import ABC, abstractmethod
import glob
import json
import os
import pickle
import threading
import cv2
import numpy as np
from avatars.face_enhancer import FaceEnhancer
from utils.avatar_prep import compute_face_yxyx, coords_sha1
from utils.device import get_device, release_vram
from utils.logger import get_logger
from utils.mouth_geometry import default_geometry, load_or_compute

try:
    from config import CONFIG
except Exception:
    CONFIG = {}

logger = get_logger("BaseAvatar")

COLOR_GRID = 40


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
        self._mouth_geom: tuple[np.ndarray, ...] | None = None
        self._region_cache: dict[tuple, tuple] = {}
        self._index_lock = threading.Lock()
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

        self._mouth_geom = load_or_compute(self.avatar_dir, self.frames, self.coords)

    def _advance_index(self) -> int:
        idx = self.index
        n_frames = len(self.frames)
        if n_frames > 1:
            self.index += self.direction
            if self.index >= n_frames - 1:
                self.index = n_frames - 1
                self.direction = -1
            elif self.index <= 0:
                self.index = 0
                self.direction = 1
        return idx

    def reserve_frame_sequence(self, count: int) -> list[int]:
        """Sinh trước dãy chỉ số khung nền ping-pong tiếp nối liên tục từ self.index / self.direction."""
        with self._index_lock:
            return [self._advance_index() for _ in range(max(0, int(count)))]

    def seek_base_frame(self, idx: int, direction: int):
        """Đưa con trỏ khung nền về đúng khung vừa hiển thị (khi câu nói bị ngắt giữa chừng)."""
        with self._index_lock:
            self.index = max(0, min(len(self.frames) - 1, int(idx)))
            self.direction = 1 if direction >= 0 else -1

    def next_base_frame(self) -> tuple[int, np.ndarray]:
        with self._index_lock:
            idx = self._advance_index()
        return idx, self.frames[idx].copy()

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

    def _blend_region(self, frame_idx: int | None, fw: int, fh: int):
        """Vùng ghép nhỏ nhất quanh miệng của khung frame_idx: (y0, y1, x0, x1, mask, trọng số da thu nhỏ)."""
        key = (-1 if (frame_idx is None or self._mouth_geom is None) else int(frame_idx), fw, fh)
        hit = self._region_cache.get(key)
        if hit is not None:
            return hit
        if key[0] >= 0:
            full, skin, tight = (g[key[0]] for g in self._mouth_geom[:3])
        else:
            full, skin, tight = default_geometry()
        m_small = tight if self.tight_mask else full
        m = cv2.resize(m_small, (fw, fh), interpolation=cv2.INTER_CUBIC)
        ys, xs = np.nonzero(m > 1)
        if xs.size == 0:
            region = (0, 0, 0, 0, None, None)
        else:
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            skin_s = cv2.resize(skin, (COLOR_GRID, COLOR_GRID), interpolation=cv2.INTER_AREA)
            region = (y0, y1, x0, x1, np.ascontiguousarray(m[y0:y1, x0:x1]), skin_s)
        if len(self._region_cache) > 2 * len(self.frames) + 8:
            self._region_cache.clear()
        self._region_cache[key] = region
        return region

    @staticmethod
    def _skin_color_shift(roi: np.ndarray, pred: np.ndarray, skin_s: np.ndarray) -> np.ndarray:
        """Độ lệch màu/sáng tần số thấp giữa da gốc và da dự đoán, CHỈ đo trên da quanh miệng.
        Nếu đo cả trên môi gốc thì màu môi cũ bị loang xuống cằm khi miệng đổi hình dạng."""
        g = COLOR_GRID
        w = skin_s.astype(np.float32) / 255.0
        diff = (
            cv2.resize(roi, (g, g), interpolation=cv2.INTER_AREA).astype(np.float32)
            - cv2.resize(pred, (g, g), interpolation=cv2.INTER_AREA).astype(np.float32)
        )
        diff = np.clip(diff, -40.0, 40.0) * w[..., None]
        near_w = cv2.GaussianBlur(w, (0, 0), 2.5)
        far_w = cv2.GaussianBlur(w, (0, 0), 9.0)
        far = cv2.GaussianBlur(diff, (0, 0), 9.0) / (far_w[..., None] + 0.02)
        # Gần vùng da: theo sát cục bộ; giữa miệng: dùng giá trị trung bình rộng hơn
        shift = (cv2.GaussianBlur(diff, (0, 0), 2.5) + 0.15 * far) / (near_w[..., None] + 0.15)
        return np.clip(shift, -30.0, 30.0)

    @staticmethod
    def _sharpen_mouth(img: np.ndarray, upscale: float, amount: float) -> np.ndarray:
        """Unsharp mask có chặn: không vượt quá min/max lân cận nên không sinh quầng sáng hay răng cưa."""
        sigma = float(np.clip(0.9 * upscale, 1.0, 3.5))
        blur = cv2.GaussianBlur(img, (0, 0), sigma)
        sharp = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
        k = max(3, int(round(upscale)) | 1)
        kernel = np.ones((k, k), np.uint8)
        return cv2.min(cv2.max(sharp, cv2.erode(img, kernel)), cv2.dilate(img, kernel))

    def _pred_to_box(self, pred_face: np.ndarray, frame_idx: int | None, box: tuple[int, int, int, int]) -> np.ndarray:
        """Đưa ảnh dự đoán về đúng kích thước và tỉ lệ của hộp mặt trong khung gốc."""
        y1, y2, x1, x2 = box
        return cv2.resize(pred_face, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)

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
        ry0, ry1, rx0, rx1, mask_u8, skin_s = self._blend_region(frame_idx, fw, fh)
        if mask_u8 is None:
            return frame
        roi = frame[y1:y2, x1:x2]

        if self.face_enhancer.is_neural:
            pred_face = self.face_enhancer.enhance(pred_face)
        upscale = fw / float(pred_face.shape[1])
        low_res = min(pred_face.shape[:2]) <= 128
        if low_res:
            # Khử vân ô vuông của ảnh 96x96 trước khi phóng to, vẫn giữ mép môi
            pred_face = cv2.bilateralFilter(pred_face, d=5, sigmaColor=18, sigmaSpace=2)
        up = self._pred_to_box(pred_face, frame_idx, box)

        shift = cv2.resize(self._skin_color_shift(roi, up, skin_s), (fw, fh), interpolation=cv2.INTER_LINEAR)
        patch = up[ry0:ry1, rx0:rx1]
        if self.face_enhancer.mode not in ("off", "none"):
            patch = self._sharpen_mouth(patch, upscale, self.sharpen_amount)
        matched = patch.astype(np.float32) + shift[ry0:ry1, rx0:rx1]

        target = roi[ry0:ry1, rx0:rx1]
        m = mask_u8.astype(np.float32)[..., None] * (alpha / 255.0)
        base = target.astype(np.float32)
        target[:] = np.clip(base + (matched - base) * m + 0.5, 0, 255).astype(np.uint8)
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

    def mouth_closed(self, frame_indices: list[int]) -> np.ndarray:
        """Khung gốc nào đang khép miệng. Không có dữ liệu phân vùng thì coi như đều khép."""
        if self._mouth_geom is None:
            return np.ones(len(frame_indices), dtype=bool)
        return self._mouth_geom[3][np.asarray(frame_indices, dtype=int)] < 0.08

    @property
    def ready(self) -> bool:
        """True khi model thật đã nạp xong (không phải chế độ dự phòng)."""
        return False

    def compose_frame(self, frame_idx: int, pred_bgr: np.ndarray, blend_alpha: float = 1.0) -> np.ndarray:
        """Ghép ảnh mặt dự đoán vào khung nền frame_idx."""
        idx = max(0, min(len(self.frames) - 1, int(frame_idx)))
        frame = self.frames[idx].copy()
        box = self.get_face_yxyx(idx, frame.shape[:2])
        return self._blend_lower_face(frame, pred_bgr, box, frame_idx=idx, blend_alpha=blend_alpha)

    def _frame_from_window(self, audio_chunk: np.ndarray | None, force_lip: bool) -> np.ndarray:
        """Một khung từ cửa sổ 400 ms ([t-300ms, t+100ms]). Đường phát trực tiếp dùng cả câu theo lô;
        hàm này chỉ còn phục vụ khung nghỉ và các script đo từng khung."""
        rms = self.update_audio_48k(audio_chunk)
        if audio_chunk is None or (not force_lip and rms < 0.008):
            self.audio_16k[:] = 0.0
            return self.next_base_frame()[1]
        idx, frame = self.next_base_frame()
        if self.ready:
            try:
                k = int(round(0.3 * self.fps))
                pcm = np.pad(self.audio_16k, (0, 3200))
                chunk = self.extract_audio_chunks(pcm, k + 1)[k]
                return self.compose_frame(idx, self.infer_batch_preds([idx], [chunk])[0])
            except Exception as exc:
                if not self._err_logged:
                    self._err_logged = True
                    logger.warning(f"Lỗi suy luận {self.model_name} -> đồng bộ miệng dự phòng: {exc}")
        return self._audio_reactive_mouth(frame, idx, rms)

    def reset_state(self):
        self.audio_16k[:] = 0.0

    def load_model(self):
        pass

    batch_size = 4
    # Ước lượng ms suy luận mỗi khung; > 36 thì bộ phát tự nội suy bớt khung để kịp 25 FPS
    _avg_ms_per_frame = 5.0

    # True: chỉ ghép sát môi, giữ cằm và má gốc (dành cho model xuất ảnh độ phân giải thấp)
    tight_mask = False
    # Độ làm nét vùng miệng sau khi phóng to (0 = tắt)
    sharpen_amount = 0.9

    # Tên các thuộc tính giữ model/tensor trên GPU, lớp con khai báo để release() trả lại VRAM
    _gpu_attrs: tuple[str, ...] = ()

    def release(self):
        """Bỏ mọi tham chiếu tới model rồi trả VRAM cho GPU. Avatar không dùng lại được sau lệnh này."""
        for name in self._gpu_attrs:
            setattr(self, name, None)
        self.face_enhancer.release()
        self._region_cache.clear()
        release_vram()

    @abstractmethod
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        pass

    def render_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        return self.get_frame(audio_chunk)

    def next_frame(self) -> np.ndarray:
        return self.get_frame(None)
