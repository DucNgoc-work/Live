from abc import ABC, abstractmethod
import glob
import json
import os
import pickle
import threading
import cv2
import numpy as np
from avatars.face_enhancer import FaceEnhancer, match_skin_lab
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
        self.use_mouth_face_parsing = bool(avatar_cfg.get("use_mouth_face_parsing", True))
        self.face_enhancer = FaceEnhancer(
            device=self.device,
            mode=str(avatar_cfg.get("face_enhance", "auto")),
            weight=float(avatar_cfg.get("face_enhance_weight", 0.65)),
            mouth_only=bool(avatar_cfg.get("mouth_only_enhance", True)),
        )
        self.detail_unsharp: float = 0.0
        self.temporal_smooth: float = 0.0
        self.gesture_speed = float(np.clip(avatar_cfg.get("gesture_speed", 1.0), 0.5, 1.2))
        self.audiotype: int = 1
        self._motion_energy: float = 0.65
        self._rms_ema: float = 0.0
        self.talk_range: tuple[int, int] | None = None
        self.color_transfer_strength = float(np.clip(avatar_cfg.get("color_transfer_strength", 0.65), 0.0, 1.0))
        self.mouth_clahe_clip = float(np.clip(avatar_cfg.get("mouth_clahe_clip", 1.5), 0.0, 3.0))
        self.mouth_clahe_strength = float(np.clip(avatar_cfg.get("mouth_clahe_strength", 0.30), 0.0, 0.6))
        self._prev_pred_face: np.ndarray | None = None
        self._pos_f: float = 0.0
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

        self._mouth_geom = load_or_compute(self.avatar_dir, self.frames, self.coords) if self.use_mouth_face_parsing else None
        self.idle_range = self._find_idle_range()
        self.talk_range = self._find_talk_range()
        if self.talk_range is not None:
            self.index = self.talk_range[0]
            self._pos_f = float(self.index)

    def _find_talk_range(self) -> tuple[int, int]:
        """Đọc cửa sổ khung hình ổn định nhất từ best_talk_range.json để tránh zoom/lắc đầu mạnh."""
        n = max(1, len(self.frames))
        talk_json = os.path.join(self.avatar_dir, "best_talk_range.json")
        if os.path.isfile(talk_json):
            try:
                with open(talk_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "start" in data and "end" in data:
                    s = max(0, min(n - 1, int(data["start"])))
                    e = max(s, min(n - 1, int(data["end"])))
                    if e - s >= 5:
                        return (s, e)
            except Exception as exc:
                logger.warning(f"Không đọc được {talk_json}: {exc}")
        return (0, n - 1)

    def _active_bounds(self) -> tuple[int, int]:
        n = max(1, len(self.frames))
        lo, hi = self.talk_range if self.talk_range is not None else (0, n - 1)
        if self.idle_range is not None:
            ia, ib = self.idle_range
            if ib < lo or ia > hi:
                lo, hi = min(lo, ia), max(hi, ib)
        return (max(0, lo), min(n - 1, max(lo, hi)))

    def set_audiotype(self, audiotype: int):
        """Phân biệt rõ 3 mức năng lượng chuyển động đầu/vai: 0 (nghỉ), 1 (điềm đạm), 2 (hào hứng)."""
        try:
            at = int(audiotype)
        except Exception:
            at = 1
        at = max(0, min(2, at))
        self.audiotype = at
        self._motion_energy = {0: 0.25, 1: 0.65, 2: 1.00}[at]

    def _apply_natural_head_motion(
        self,
        frame: np.ndarray,
        rms_env: float,
        frame_idx: int,
        audiotype: int | None = None,
    ) -> np.ndarray:
        """Vi chuyển động đầu/vai rất nhẹ theo RMS giọng nói (EMA), áp dụng SAU khi ghép miệng."""
        if frame is None or frame.size == 0:
            return frame
        at = self.audiotype if audiotype is None else max(0, min(2, int(audiotype)))
        energy = {0: 0.25, 1: 0.65, 2: 1.00}[at]
        target_rms = float(np.clip(rms_env * 6.0, 0.0, 1.0)) if rms_env > 0.0 else 0.0
        self._rms_ema = 0.72 * self._rms_ema + 0.28 * target_rms
        amp = 0.22 + 0.78 * self._rms_ema if at > 0 else (0.35 + 0.20 * self._rms_ema)

        max_deg = {0: 0.20, 1: 0.38, 2: 0.60}[at]
        max_dy = {0: 0.80, 1: 1.30, 2: 2.00}[at]
        t = float(frame_idx) / float(max(1, self.fps))

        angle = max_deg * amp * (0.65 * np.sin(2.0 * np.pi * 0.27 * t) + 0.35 * np.sin(2.0 * np.pi * 0.58 * t))
        dy = max_dy * amp * (0.60 * np.sin(2.0 * np.pi * 0.32 * t) + 0.40 * np.cos(2.0 * np.pi * 0.85 * t))
        dx = 0.45 * energy * amp * np.sin(2.0 * np.pi * 0.19 * t)
        if abs(angle) < 0.02 and abs(dy) < 0.08 and abs(dx) < 0.08:
            return frame

        h, w = frame.shape[:2]
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.85), angle, 1.012)
        M[0, 2] += dx
        M[1, 2] += dy
        return cv2.warpAffine(
            frame,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _find_idle_range(self) -> tuple[int, int] | None:
        """Đoạn khung gốc liền nhau dài nhất có miệng khép tự nhiên, dùng làm hình chờ (không cần model).
        Ưu tiên đọc idle_indices.json nếu có."""
        idle_json = os.path.join(self.avatar_dir, "idle_indices.json")
        if os.path.isfile(idle_json):
            try:
                with open(idle_json, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list) and raw:
                    n = len(self.frames)
                    idxs = sorted({int(i) for i in raw if 0 <= int(i) < n})
                    best, start, prev = (0, 0), None, None
                    for i in idxs + [None]:
                        if i is not None and start is None:
                            start = prev = i
                        elif i is not None and i == prev + 1:
                            prev = i
                        elif start is not None:
                            if prev - start + 1 > best[1] - best[0] + 1:
                                best = (start, prev)
                            start = i
                            prev = i
                    if best[1] - best[0] >= 5:
                        return best
            except Exception as exc:
                logger.warning(f"Không đọc được {idle_json}: {exc}")

        if self._mouth_geom is None:
            return None
        openness = np.convolve(np.pad(self._mouth_geom[3], 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        best, start = (0, 0), None
        for i, closed in enumerate(list(openness < 0.08) + [False]):
            if closed and start is None:
                start = i
            elif not closed and start is not None:
                if i - start > best[1] - best[0] + 1:
                    best = (start, i - 1)
                start = None
        return best if best[1] - best[0] >= 5 else None

    def _advance_index(self) -> int:
        idx = self.index
        lo, hi = self._active_bounds()
        if hi > lo:
            step = max(1, int(round(self.gesture_speed)))
            self.index = idx + self.direction * step
            if self.index >= hi:
                self.index = hi
                self.direction = -1
            elif self.index <= lo:
                self.index = lo
                self.direction = 1
            self._pos_f = float(self.index)
        return max(0, min(len(self.frames) - 1, idx))

    def reserve_frame_sequence(self, count: int) -> list[int]:
        """Sinh trước dãy chỉ số khung nền ping-pong tiếp nối liên tục từ self.index / self.direction."""
        with self._index_lock:
            return [self._advance_index() for _ in range(max(0, int(count)))]

    def plan_speech_sequence(self, start: int, direction: int, count: int) -> list[int]:
        """Dãy khung nền liên tục cho một câu nói: đi trong cửa sổ ổn định (best_talk_range)
        và về đúng đoạn khép miệng khi hết câu, giữ chỉ số nguyên để không mờ mắt/kính."""
        count = max(0, int(count))
        if count <= 1:
            return [start] * count
        lo, hi = self._active_bounds()
        span = hi - lo + 1
        start = max(lo, min(hi, int(start)))
        if span <= 1:
            return [lo] * count
        dist = max(0, int(round((count - 1) * max(1.0, self.gesture_speed))))
        if dist == 0:
            return [start] * count
        period = max(1, 2 * (span - 1))

        def fold(u: int) -> int:
            u %= period
            return lo + (u if u < span else period - u)

        a, b = self.idle_range if self.idle_range is not None else (lo, hi)
        s_rel = start - lo
        u0 = s_rel if direction >= 0 else (period - s_rel) % period
        turns = [t for t in range(dist + 1) if a <= fold(u0 + 2 * t - dist) <= b]
        turn = dist if (dist in turns or not turns) else max(turns, key=lambda t: min(t, dist - t))
        raw_seq = [fold(u0 + k if k <= turn else u0 + 2 * turn - k) for k in range(dist + 1)]
        return [int(raw_seq[int(round(k * dist / float(count - 1)))]) for k in range(count)]

    def seek_base_frame(self, idx: int, direction: int):
        """Đưa con trỏ khung nền về đúng khung vừa hiển thị (khi câu nói bị ngắt giữa chừng)."""
        with self._index_lock:
            self.index = max(0, min(len(self.frames) - 1, int(idx)))
            self._pos_f = float(self.index)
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

    def _blend_region(self, frame_idx: int | None, fw: int, fh: int, use_face_parse: bool = True):
        """Vùng ghép nhỏ nhất quanh miệng của khung frame_idx: (y0, y1, x0, x1, mask, trọng số da thu nhỏ)."""
        use_idx = use_face_parse and frame_idx is not None and self._mouth_geom is not None
        key = (-1 if not use_idx else int(frame_idx), fw, fh)
        hit = self._region_cache.get(key)
        if hit is not None:
            return hit
        if key[0] >= 0:
            full, skin, tight = (g[key[0]] for g in self._mouth_geom[:3])
        else:
            full, skin, tight = default_geometry()
        m_small = tight if self.tight_mask else full
        m_raw = cv2.resize(m_small, (fw, fh), interpolation=cv2.INTER_CUBIC)
        # Làm mềm viền ngoài tỉ lệ theo kích thước mặt để xóa gờ oval cứng, chỉ ép lõi đã thu gọn 7x7 về 255
        k = max(15, int(round(min(fw, fh) * 0.09)) | 1)
        m = cv2.GaussianBlur(m_raw, (k, k), 0)
        core = cv2.erode((m_raw >= 240).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)
        core_soft = cv2.GaussianBlur(core.astype(np.float32) * 255.0, (0, 0), 3.0)
        m = np.maximum(m, np.clip(core_soft, 0, 255).astype(np.uint8))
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
        roi_g = roi if roi.shape[:2] == (g, g) else cv2.resize(roi, (g, g), interpolation=cv2.INTER_AREA)
        pred_g = pred if pred.shape[:2] == (g, g) else cv2.resize(pred, (g, g), interpolation=cv2.INTER_AREA)
        diff = (roi_g.astype(np.float32) - pred_g.astype(np.float32))
        diff = np.clip(diff, -40.0, 40.0) * w[..., None]
        near_w = cv2.GaussianBlur(w, (0, 0), 2.5)
        far_w = cv2.GaussianBlur(w, (0, 0), 9.0)
        far = cv2.GaussianBlur(diff, (0, 0), 9.0) / (far_w[..., None] + 0.02)
        # Gần vùng da: theo sát cục bộ; giữa miệng: dùng giá trị trung bình rộng hơn
        shift = (cv2.GaussianBlur(diff, (0, 0), 2.5) + 0.15 * far) / (near_w[..., None] + 0.15)
        # Giữ nguyên độ sáng liên tục quanh cằm nhưng giảm 75% dịch sắc độ để môi không bị nhạt màu
        luma = shift.mean(axis=-1, keepdims=True)
        shift = luma + 0.25 * (shift - luma)
        return np.clip(shift, -30.0, 30.0)

    @staticmethod
    def _sharpen_mouth(img: np.ndarray, upscale: float, amount: float, detail_amount: float = 0.0) -> np.ndarray:
        """Unsharp mask có chặn: không vượt quá min/max lân cận nên không sinh quầng sáng hay răng cưa."""
        out = img
        if amount > 0.001:
            sigma = float(np.clip(0.9 * upscale, 1.0, 3.5))
            blur = cv2.GaussianBlur(out, (0, 0), sigma)
            sharp = cv2.addWeighted(out, 1.0 + amount, blur, -amount, 0)
            k = max(3, int(round(upscale)) | 1)
            kernel = np.ones((k, k), np.uint8)
            out = cv2.min(cv2.max(sharp, cv2.erode(out, kernel)), cv2.dilate(out, kernel))
        if detail_amount > 0.001:
            sigma_d = float(np.clip(0.45 * upscale, 0.65, 1.6))
            blur_d = cv2.GaussianBlur(out, (0, 0), sigma_d)
            sharp_d = cv2.addWeighted(out, 1.0 + detail_amount, blur_d, -detail_amount, 0)
            kernel_d = np.ones((3, 3), np.uint8)
            out = cv2.min(cv2.max(sharp_d, cv2.erode(out, kernel_d)), cv2.dilate(out, kernel_d))
        return out

    def _pred_to_box(self, pred_face: np.ndarray, frame_idx: int | None, box: tuple[int, int, int, int]) -> np.ndarray:
        """Đưa ảnh dự đoán về đúng kích thước và tỉ lệ của hộp mặt trong khung gốc."""
        y1, y2, x1, x2 = box
        return cv2.resize(pred_face, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)

    def _blend_lower_face(
        self,
        frame: np.ndarray,
        pred_face: np.ndarray,
        box: tuple[int, int, int, int],
        frame_idx: int | None = None,
        blend_alpha: float = 1.0,
        use_face_parse: bool = True,
    ) -> np.ndarray:
        alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        if alpha <= 0.001:
            self._prev_pred_face = None
            return frame

        y1, y2, x1, x2 = box
        fh, fw = y2 - y1, x2 - x1
        ry0, ry1, rx0, rx1, mask_u8, skin_s = self._blend_region(
            frame_idx, fw, fh, use_face_parse=use_face_parse
        )
        if mask_u8 is None:
            return frame
        roi = frame[y1:y2, x1:x2]

        if self.temporal_smooth > 0.001:
            ts = float(np.clip(self.temporal_smooth, 0.0, 0.45))
            if self._prev_pred_face is not None and self._prev_pred_face.shape == pred_face.shape:
                max_delta = float(getattr(self, "max_frame_delta", 0.0) or 0.0)
                if max_delta > 0.0:
                    prev_f = self._prev_pred_face.astype(np.float32)
                    diff_f = pred_face.astype(np.float32) - prev_f
                    # Giới hạn nhẹ biên độ nhảy đột ngột giữa 2 khung liên tiếp để miệng mở/khép mềm mại hơn
                    damped = prev_f + np.clip(diff_f, -max_delta, max_delta)
                    pred_face = np.clip(damped * (1.0 - ts) + prev_f * ts + 0.5, 0, 255).astype(np.uint8)
                else:
                    pred_face = cv2.addWeighted(pred_face, 1.0 - ts, self._prev_pred_face, ts, 0)
            self._prev_pred_face = pred_face.copy()

        if self.face_enhancer.is_neural:
            pred_face = self.face_enhancer.enhance(pred_face)
        upscale = fw / float(pred_face.shape[1])
        low_res = min(pred_face.shape[:2]) <= 128
        if low_res:
            # Khử vân ô vuông của ảnh 96x96 trước khi phóng to, vẫn giữ mép môi
            pred_face = cv2.bilateralFilter(pred_face, d=5, sigmaColor=18, sigmaSpace=2)
        up = self._pred_to_box(pred_face, frame_idx, box)
        patch = up[ry0:ry1, rx0:rx1]
        if self.color_transfer_strength > 0.01:
            patch, up_s = match_skin_lab(
                up, roi, skin_s, strength=self.color_transfer_strength, target_patch=patch, return_small=True
            )
            shift_s = self._skin_color_shift(roi, up_s, skin_s)
        else:
            shift_s = self._skin_color_shift(roi, up, skin_s)
        shift = cv2.resize(shift_s, (fw, fh), interpolation=cv2.INTER_LINEAR)
        if self.face_enhancer.mode not in ("off", "none"):
            patch = self.face_enhancer.enhance_mouth_patch(
                patch,
                mask_u8,
                upscale,
                self.sharpen_amount,
                self.detail_unsharp,
                self.mouth_clahe_clip,
                self.mouth_clahe_strength,
            )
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

    def compose_frame(
        self,
        frame_idx: int,
        pred_bgr: np.ndarray,
        blend_alpha: float = 1.0,
        rms_env: float | None = None,
        motion_frame_idx: int | None = None,
        audiotype: int | None = None,
    ) -> np.ndarray:
        """Ghép ảnh mặt dự đoán vào khung nền frame_idx, sau đó mới áp vi chuyển động đầu/vai."""
        idx = max(0, min(len(self.frames) - 1, int(frame_idx)))
        frame = self.frames[idx].copy()
        box = self.get_face_yxyx(idx, frame.shape[:2])
        out = self._blend_lower_face(frame, pred_bgr, box, frame_idx=idx, blend_alpha=blend_alpha)
        if rms_env is not None:
            m_idx = idx if motion_frame_idx is None else int(motion_frame_idx)
            out = self._apply_natural_head_motion(out, float(rms_env), m_idx, audiotype=audiotype)
        return out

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
        self._prev_pred_face = None
        self._rms_ema = 0.0

    def load_model(self):
        pass

    batch_size = 4
    # Ước lượng ms suy luận mỗi khung; > 36 thì bộ phát tự nội suy bớt khung để kịp 25 FPS
    _avg_ms_per_frame = 5.0

    # True: chỉ ghép sát môi, giữ cằm và má gốc (dành cho model xuất ảnh độ phân giải thấp)
    tight_mask = False
    # Độ làm nét vùng miệng sau khi phóng to (0 = tắt)
    sharpen_amount = 0.28

    # Tên các thuộc tính giữ model/tensor trên GPU, lớp con khai báo để release() trả lại VRAM
    _gpu_attrs: tuple[str, ...] = ()

    def release(self):
        """Bỏ mọi tham chiếu tới model rồi trả VRAM cho GPU. Avatar không dùng lại được sau lệnh này."""
        for name in self._gpu_attrs:
            setattr(self, name, None)
        self.face_enhancer.release()
        self._prev_pred_face = None
        self._region_cache.clear()
        release_vram()

    @abstractmethod
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        pass

    def render_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        return self.get_frame(audio_chunk)

    def next_frame(self) -> np.ndarray:
        return self.get_frame(None)
