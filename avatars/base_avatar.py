from abc import ABC, abstractmethod
import glob
import json
import os
import pickle
import cv2
import numpy as np
from config import CONFIG, get_gesture_speed
from utils.device import get_device
from utils.logger import get_logger
from avatars.face_enhancer import (
    apply_lab_color_transfer,
    apply_unsharp_mask_fast,
    apply_y_unsharp_mask,
    enhance_face_roi,
    enhance_mouth_roi_cv,
    get_shared_face_parser,
)

try:
    from scipy.signal import resample_poly as _resample_poly
    HAS_SCIPY_RESAMPLE = True
except Exception:
    _resample_poly = None
    HAS_SCIPY_RESAMPLE = False

logger = get_logger("BaseAvatar")


def build_outer_feather_mask(
    core_mask_u8: np.ndarray,
    feather_px: int = 10,
    edge_guard_px: int = 3,
) -> np.ndarray:
    """
    Tạo mặt nạ hòa trộn CHỈ làm mềm phần viền ngoài (outer-only cosine feather):
    - Bên trong core_mask (môi, răng, khoang miệng): giữ tuyệt đối 1.000 -> không bao giờ làm mờ hay lộ miệng gốc.
    - Viền ngoài trong phạm vi feather_px: chuyển mượt theo hàm cosine từ 1.0 -> 0.0.
    - Sát mép hộp crop (edge_guard_px): vuốt mượt về 0 để tuyệt đối không lộ viền hình chữ nhật.
    """
    h, w = core_mask_u8.shape[:2]
    core_bin = (core_mask_u8 > 127).astype(np.uint8)
    guard = max(0, int(edge_guard_px))
    if guard > 0 and h > guard * 2 + 4 and w > guard * 2 + 4:
        core_bin[:guard, :] = 0
        core_bin[-guard:, :] = 0
        core_bin[:, :guard] = 0
        core_bin[:, -guard:] = 0

    inv = (1 - core_bin).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    fpx = max(2.0, float(feather_px))
    t = np.clip(dist / fpx, 0.0, 1.0)
    alpha = 0.5 * (1.0 + np.cos(np.pi * t))
    # Làm mịn nhẹ phần viền chuyển tiếp bằng Gaussian Feather nhưng khóa tuyệt đối lõi core = 1.000
    k = max(3, (int(round(fpx * 0.6)) | 1))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (k, k), 0)
    alpha[core_bin > 0] = 1.0

    if guard > 0 and h > guard * 2 and w > guard * 2:
        ramp = np.linspace(0.0, 1.0, guard, dtype=np.float32)
        alpha[:guard, :] *= ramp[:, None]
        alpha[-guard:, :] *= ramp[::-1, None]
        alpha[:, :guard] *= ramp[None, :]
        alpha[:, -guard:] *= ramp[None, ::-1]

    return alpha.astype(np.float32)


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
        self.fps = int(fps)
        self.img_size = img_size
        self.device = get_device()
        self.avatar_dir = os.path.join("data", "avatars", avatar_id)
        self.source_video = video_path or os.path.join(self.avatar_dir, "source.mp4")
        self.video_path = self.source_video
        self.frames_dir = os.path.join(self.avatar_dir, "frames")

        self.frames: list[np.ndarray] = []
        self.coords: list[list[int]] = []
        self.landmark_coords: list[tuple[int, int, int, int]] = []  # (x1, y1, x2, y2) từ coords.pkl (chuẩn Ultralight)
        self.index = 0
        self._frame_pos: float = 0.0
        self.direction = 1
        self._err_logged = False
        # Cửa sổ 400ms @ 16kHz (6400 mẫu) ĐỐI XỨNG quanh thời điểm khung hình hiện tại [t - 200ms, t + 200ms]
        self.audio_16k = np.zeros(6400, dtype=np.float32)
        # 25fps = 40ms = 640 mẫu @ 16kHz
        self.samples_per_video_frame_16k = max(1, int(round(16000.0 / float(max(1, self.fps)))))

        webrtc_cfg = CONFIG.get("webrtc", {}) or {}
        self.silence_rms_threshold = float(webrtc_cfg.get("silence_rms_threshold", 0.008) or 0.008)
        self.silence_fade_frames = max(1, int(webrtc_cfg.get("silence_fade_frames", 5) or 5))
        self._speech_alpha: float = 0.0
        self._last_fade_pred: np.ndarray | None = None
        self._mask_cache: dict[tuple, np.ndarray] = {}
        self._mouth_parse_cache: dict[int, np.ndarray] = {}
        self._precomputed_mouth_masks: np.ndarray | None = None
        self.active_mask_mode: str = "elliptical_blending"
        self._ema_box: np.ndarray | None = None
        self._idle_stride: int = 1
        self._active_audiotype: int = 1
        self.motion_stride: int = 1  # Điều khiển bởi POST /set_audiotype (0=đứng yên, 1=bình thường, 2=sôi động)
        self._idle_closed_indices: list[int] = []
        self._idle_closed_frames: list[np.ndarray] = []
        self._idle_idx: int = 0
        self._idle_dir: int = 1
        self._building_idle: bool = False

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

        masks_npz = os.path.join(self.avatar_dir, "mouth_masks.npz")
        if os.path.isfile(masks_npz):
            try:
                data = np.load(masks_npz)
                if "masks" in data and data["masks"].ndim == 3 and data["masks"].shape[0] > 0:
                    self._precomputed_mouth_masks = data["masks"].astype(np.uint8, copy=False)
                    self.active_mask_mode = "face_parsing_precomputed"
                    logger.info(
                        f"[{self.model_name}] Nạp {len(self._precomputed_mouth_masks)} mặt nạ BiSeNet precomputed từ {masks_npz}"
                    )
            except Exception as exc:
                logger.warning(f"[{self.model_name}] Bỏ qua mouth_masks.npz lỗi ({exc}) -> dùng mặt nạ elip mềm.")

        coords_path = os.path.join(self.avatar_dir, "coords.json")
        coords_pkl_path = os.path.join(self.avatar_dir, "coords.pkl")

        if os.path.exists(coords_pkl_path):
            try:
                with open(coords_pkl_path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, (list, tuple)) and len(item) == 4:
                            x1, y1, x2, y2 = [int(v) for v in item]
                            self.landmark_coords.append((x1, y1, x2, y2))
            except Exception as exc:
                logger.warning(f"Không đọc được {coords_pkl_path}: {exc}")

        if os.path.exists(coords_path):
            try:
                with open(coords_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.coords = data
            except Exception as exc:
                logger.warning(f"Không đọc được {coords_path}: {exc}")
        elif self.landmark_coords:
            self.coords = [
                [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]
                for (x1, y1, x2, y2) in self.landmark_coords
            ]

    def next_base_frame(self) -> tuple[int, np.ndarray]:
        """Phát tuần tự trong vùng cử chỉ tự nhiên (cắt 2 đầu tĩnh khi n>=150), giữ liên tục _frame_pos + cross-fade 8 frame."""
        n = len(self.frames)
        if n <= 1:
            return 0, self.frames[0].copy()

        win_start = 25 if n >= 150 else 0
        win_end = (n - 26) if n >= 150 else (n - 1)
        pos = float(max(float(win_start), min(float(win_end), getattr(self, "_frame_pos", float(max(win_start, self.index))))))
        idx0 = int(np.floor(pos))
        idx1 = min(win_end, idx0 + 1)
        frac = pos - float(idx0)
        if frac > 0.005 and idx1 != idx0:
            frame = cv2.addWeighted(self.frames[idx0], 1.0 - frac, self.frames[idx1], frac, 0)
        else:
            frame = self.frames[idx0].copy()

        idx = max(win_start, min(win_end, int(round(pos))))
        span = win_end - win_start + 1
        if span > 24:
            fade_n = 8
            if idx >= win_end - fade_n + 1:
                w = float(idx - (win_end - fade_n)) / float(fade_n)
                partner_idx = max(win_start, win_end - (idx - (win_end - fade_n)))
                frame = cv2.addWeighted(frame, 1.0 - 0.35 * w, self.frames[partner_idx], 0.35 * w, 0)
            elif idx < win_start + fade_n and self.direction == -1:
                w = float((win_start + fade_n) - idx) / float(fade_n)
                partner_idx = min(win_end, win_start + fade_n + (idx - win_start))
                frame = cv2.addWeighted(frame, 1.0 - 0.35 * w, self.frames[partner_idx], 0.35 * w, 0)

        step = max(0, int(getattr(self, "motion_stride", 1)))
        if step > 0:
            g_speed = float(get_gesture_speed())
            pos += float(self.direction) * float(step) * g_speed
            if pos >= float(win_end):
                pos = float(win_end)
                self.direction = -1
            elif pos <= float(win_start):
                pos = float(win_start)
                self.direction = 1
            self._frame_pos = pos
            self.index = max(win_start, min(win_end, int(round(pos))))
        return idx, frame

    def set_audiotype(self, audiotype: int = 1):
        """Biên đạo cử động đầu/vai: khóa chuẩn 25fps (0: tĩnh, 1+: tốc độ tự nhiên 1x, không tua nhanh)."""
        at = int(audiotype)
        self._active_audiotype = at
        self.motion_stride = 0 if at <= 0 else 1

    def _select_natural_closed_idle_frames(self, count: int = 45) -> None:
        """
        Chọn đoạn khung hình GỐC sắc nét (KHÔNG chạy qua AI gây mờ môi) có miệng ngậm tự nhiên nhất
        làm vòng lặp nghỉ (idle).
        """
        if self._idle_closed_indices:
            return
        n_total = len(self.frames)
        if n_total == 0:
            return
        if n_total == 1:
            self._idle_closed_indices = [0]
            return

        # Ưu tiên nạp danh sách khung idle đã tiền xử lý & lưu sẵn (nếu khớp số khung)
        idle_json = os.path.join(self.avatar_dir, "idle_indices.json")
        if os.path.isfile(idle_json):
            try:
                with open(idle_json, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, list) and saved and all(isinstance(i, int) and 0 <= i < n_total for i in saved):
                    self._idle_closed_indices = list(saved)
                    self._idle_idx = 0
                    self._idle_dir = 1
                    logger.info(
                        f"[{self.model_name}] Nạp {len(self._idle_closed_indices)} khung idle HD ngậm miệng từ {idle_json}."
                    )
                    return
            except Exception:
                pass

        scores: list[float] = []
        for i, fr in enumerate(self.frames):
            try:
                y1, y2, x1, x2 = self.get_face_yxyx(i, fr.shape[:2], add_default_bottom_pad=False)
                fh, fw = y2 - y1, x2 - x1
                my1 = y1 + int(round(fh * 0.66))
                my2 = y1 + int(round(fh * 0.86))
                mx1 = x1 + int(round(fw * 0.32))
                mx2 = x1 + int(round(fw * 0.68))
                roi = fr[my1:my2, mx1:mx2]
                if roi.size < 16:
                    scores.append(1e6)
                    continue
                lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
                l_ch = lab[:, :, 0].astype(np.float32)
                # Khoang miệng tối (L < 55) + tương phản dọc lớn => miệng đang mở to
                dark_ratio = float(np.mean(l_ch < 55.0))
                gy = float(np.mean(np.abs(np.diff(l_ch, axis=0)))) if l_ch.shape[0] > 1 else 0.0
                # Răng trắng lộ ra giữa môi (L > 185, vùng chroma thấp)
                ab = np.abs(lab[:, :, 1].astype(np.float32) - 128.0) + np.abs(lab[:, :, 2].astype(np.float32) - 128.0)
                teeth_ratio = float(np.mean((l_ch > 180.0) & (ab < 18.0)))
                scores.append(dark_ratio * 100.0 + teeth_ratio * 60.0 + gy * 0.25)
            except Exception:
                scores.append(1e6)

        win_len = max(1, min(int(count), n_total))
        best_start = 0
        best_avg = float("inf")
        for s in range(0, n_total - win_len + 1):
            avg = sum(scores[s : s + win_len]) / float(win_len)
            if avg < best_avg:
                best_avg = avg
                best_start = s

        # Nếu đoạn liên tiếp tốt nhất vẫn quá cao, fallback sang top 16 khung ngậm miệng nhất theo thứ tự
        if best_avg >= 1e5:
            top_k = max(1, min(16, n_total))
            self._idle_closed_indices = sorted(range(n_total), key=lambda k: scores[k])[:top_k]
        else:
            self._idle_closed_indices = list(range(best_start, best_start + win_len))

        self._idle_idx = 0
        self._idle_dir = 1
        logger.info(
            f"[{self.model_name}] Đã chọn {len(self._idle_closed_indices)} khung hình gốc HD SẮC NÉT "
            f"(ngậm miệng tự nhiên, idx={self._idle_closed_indices[0]}..{self._idle_closed_indices[-1]}) cho idle '{self.avatar_id}'."
        )

    def _ensure_idle_closed_frames(self, count: int = 24) -> None:
        """Tạo sẵn vòng lặp idle ngậm miệng tự nhiên bằng tín hiệu âm thanh im lặng (zeros) qua model nếu khả dụng."""
        if self._idle_closed_frames:
            return
        self._select_natural_closed_idle_frames(count=max(24, int(count)))
        if getattr(self, "model", None) is None or not callable(getattr(self, "render_muxed_frames", None)):
            return
        if self._building_idle:
            return
        self._building_idle = True
        saved_idx, saved_pos, saved_dir = self.index, self._frame_pos, self.direction
        try:
            src_indices = list(self._idle_closed_indices[: max(12, min(24, int(count)))])
            if not src_indices:
                return
            self.index = src_indices[0]
            self._frame_pos = float(src_indices[0])
            self.direction = 1
            n_idle = len(src_indices)
            silence_48k = np.zeros(int(round(n_idle * 48000.0 / float(max(1, self.fps)))), dtype=np.int16)
            res = self.render_muxed_frames(silence_48k, n_frames=n_idle, fps=self.fps, offset_frames=0, batch_size=4)
            frames = res[0] if isinstance(res, tuple) else res
            if frames:
                self._idle_closed_frames = list(frames)
                self._idle_idx = 0
                self._idle_dir = 1
                logger.info(
                    f"[{self.model_name}] Đã dựng sẵn {len(self._idle_closed_frames)} khung idle NGẬM MIỆNG (zeros silence) cho '{self.avatar_id}'."
                )
        except Exception as exc:
            logger.warning(f"[{self.model_name}] Bỏ qua dựng idle ngậm miệng ({exc}) -> dùng khung gốc.")
        finally:
            self.index, self._frame_pos, self.direction = saved_idx, saved_pos, saved_dir
            self._building_idle = False

    def next_idle_frame(self) -> np.ndarray:
        """Trả về khung hình nghỉ ngậm miệng tự nhiên (ưu tiên vòng lặp _idle_closed_frames) lặp ping-pong mượt."""
        if self._idle_closed_frames:
            m = len(self._idle_closed_frames)
            pos = max(0, min(m - 1, self._idle_idx))
            frame = self._idle_closed_frames[pos].copy()
            if m > 1:
                self._idle_idx += self._idle_dir
                if self._idle_idx >= m - 1:
                    self._idle_idx = m - 1
                    self._idle_dir = -1
                elif self._idle_idx <= 0:
                    self._idle_idx = 0
                    self._idle_dir = 1
            return frame
        if not self._idle_closed_indices:
            self._select_natural_closed_idle_frames(count=45)
        if self._idle_closed_indices:
            m = len(self._idle_closed_indices)
            pos = max(0, min(m - 1, self._idle_idx))
            src_idx = self._idle_closed_indices[pos]
            frame = self.frames[src_idx].copy()
            if m > 12:
                fade_n = 6
                if pos >= m - fade_n:
                    w = float(pos - (m - fade_n)) / float(fade_n)
                    partner = self._idle_closed_indices[max(0, (m - 1) - pos)]
                    frame = cv2.addWeighted(frame, 1.0 - 0.35 * w, self.frames[partner], 0.35 * w, 0)
            if m > 1:
                self._idle_idx += self._idle_dir
                if self._idle_idx >= m - 1:
                    self._idle_idx = m - 1
                    self._idle_dir = -1
                elif self._idle_idx <= 0:
                    self._idle_idx = 0
                    self._idle_dir = 1
            return frame
        return self.next_base_frame()[1]

    def warmup(self):
        """Chạy mồi 1 khung hình giả + chọn/dựng sẵn khung idle ngậm miệng lúc khởi động."""
        try:
            dummy = (np.sin(2.0 * np.pi * 220.0 * np.arange(19200) / 48000.0) * 10000.0).astype(np.int16)
            saved_idx, saved_pos, saved_dir = self.index, self._frame_pos, self.direction
            self.get_frame(dummy, force_lip=True)
            self.index, self._frame_pos, self.direction = saved_idx, saved_pos, saved_dir
            self._speech_alpha = 0.0
            self._last_fade_pred = None
            self.audio_16k[:] = 0.0
            self._select_natural_closed_idle_frames(count=45)
        except Exception:
            pass

    def get_face_yxyx(
        self,
        idx: int,
        frame_shape: tuple[int, int],
        pads: tuple[int, int, int, int] | None = None,
        add_default_bottom_pad: bool = True,
    ) -> tuple[int, int, int, int]:
        """
        Trả về tọa độ (y1, y2, x1, x2) chính xác theo từng khung hình.
        - pads=(top, bottom, left, right): mở rộng biên chuẩn Wav2Lip (tỉ lệ theo chiều cao mặt)
        - add_default_bottom_pad=False: giữ nguyên tọa độ tuyệt đối không cộng 8% (tránh lệch pixel cho Ultralight/MuseTalk).
        """
        H, W = frame_shape
        if idx < len(self.coords) and self.coords[idx] and len(self.coords[idx]) == 4:
            a, b, c, d = [int(v) for v in self.coords[idx]]
            x1, y1, x2, y2 = a, b, a + c, b + d
            if x2 > W + 4 or y2 > H + 4 or c <= 20 or d <= 20:
                y1, y2, x1, x2 = a, b, c, d
            if pads is not None and len(pads) == 4:
                pt, pb, pl, pr = [int(v) for v in pads]
                y1 = max(0, y1 - pt)
                y2 = min(H, y2 + pb)
                x1 = max(0, x1 - pl)
                x2 = min(W, x2 + pr)
            elif add_default_bottom_pad:
                pad_b = int((y2 - y1) * 0.08)
                y1 = max(0, y1)
                y2 = min(H, y2 + pad_b)
                x1 = max(0, x1)
                x2 = min(W, x2)
            else:
                y1 = max(0, y1)
                y2 = min(H, y2)
                x1 = max(0, x1)
                x2 = min(W, x2)
            if y2 - y1 > 24 and x2 - x1 > 24:
                return y1, y2, x1, x2
        return int(H * 0.15), int(H * 0.78), int(W * 0.25), int(W * 0.75)

    def update_audio_48k(self, audio_window_48k: np.ndarray | None) -> float:
        """
        Giảm tần số lấy mẫu 48kHz -> 16kHz có lọc chống răng cưa (polyphase FIR)
        và đo năng lượng RMS ngay tại vùng trung tâm (±60ms quanh t_target).
        """
        if audio_window_48k is None or len(audio_window_48k) == 0:
            self.audio_16k[:] = 0.0
            return 0.0
        raw = np.asarray(audio_window_48k).reshape(-1)
        if np.issubdtype(raw.dtype, np.integer):
            arr = raw.astype(np.float32) / 32768.0
        else:
            arr = raw.astype(np.float32)
            if arr.size and np.max(np.abs(arr)) > 1.5:
                arr = arr / 32768.0

        n = (len(arr) // 3) * 3
        if n >= 3:
            if HAS_SCIPY_RESAMPLE and _resample_poly is not None:
                pcm_16k = _resample_poly(arr[:n], up=1, down=3).astype(np.float32, copy=False)
            else:
                pcm_16k = arr[:n].reshape(-1, 3).mean(axis=1).astype(np.float32)
        else:
            pcm_16k = np.zeros(320, dtype=np.float32)

        target_len = len(self.audio_16k)
        if len(pcm_16k) >= target_len:
            self.audio_16k = pcm_16k[-target_len:].astype(np.float32, copy=False)
        else:
            self.audio_16k = np.concatenate([self.audio_16k[len(pcm_16k):], pcm_16k]).astype(np.float32)

        # Đo RMS đúng vùng trung tâm ±60ms quanh t_target (index 2240..4160 của cửa sổ 6400 mẫu = 400ms)
        center = target_len // 2
        half_probe = 960  # 60ms @ 16kHz
        probe = self.audio_16k[center - half_probe : center + half_probe]
        return float(np.sqrt(np.mean(probe ** 2)))

    def smooth_box_ema(
        self,
        box: tuple[int, int, int, int],
        frame_shape: tuple[int, int],
        alpha: float = 0.75,
    ) -> tuple[int, int, int, int]:
        """Làm mượt tọa độ khung miệng (EMA 0.75 hiện tại + 0.25 trước đó) để hết rung giật."""
        H, W = frame_shape
        cur = np.asarray(box, dtype=np.float32)
        if self._ema_box is None or self._ema_box.shape != (4,):
            self._ema_box = cur.copy()
        else:
            box_size = max(24.0, float(max(cur[1] - cur[0], cur[3] - cur[2])))
            if float(np.max(np.abs(cur - self._ema_box))) > box_size * 0.25:
                self._ema_box = cur.copy()
            else:
                a = max(0.3, min(1.0, float(alpha)))
                self._ema_box = a * cur + (1.0 - a) * self._ema_box
        y1 = max(0, min(H - 2, int(round(self._ema_box[0]))))
        y2 = max(y1 + 2, min(H, int(round(self._ema_box[1]))))
        x1 = max(0, min(W - 2, int(round(self._ema_box[2]))))
        x2 = max(x1 + 2, min(W, int(round(self._ema_box[3]))))
        return y1, y2, x1, x2

    def get_mouth_chin_mask(
        self,
        idx: int,
        roi_bgr: np.ndarray,
        feather_ksize: int = 11,
    ) -> np.ndarray | None:
        """Ưu tiên mặt nạ BiSeNet precomputed (<0.2ms/frame CPU); fallback runtime BiSeNet nếu bật; hoặc None -> elip mềm."""
        fh, fw = roi_bgr.shape[:2]
        if self._precomputed_mouth_masks is not None and len(self._precomputed_mouth_masks) > 0:
            pm = self._precomputed_mouth_masks[max(0, min(len(self._precomputed_mouth_masks) - 1, int(idx)))]
            alpha = cv2.resize(pm, (fw, fh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            guard = 5
            if fh > guard * 2 and fw > guard * 2:
                ramp = np.linspace(0.0, 1.0, guard, dtype=np.float32)
                alpha[:guard, :] *= ramp[:, None]
                alpha[-guard:, :] *= ramp[::-1, None]
                alpha[:, :guard] *= ramp[None, :]
                alpha[:, -guard:] *= ramp[None, ::-1]
            return np.clip(alpha, 0.0, 1.0).astype(np.float32)

        if not bool((CONFIG.get("avatar", {}) or {}).get("use_mouth_face_parsing", False)):
            return None
        cached = self._mouth_parse_cache.get(idx)
        if cached is not None and cached.shape[:2] == (fh, fw):
            return cached
        parser = get_shared_face_parser()
        if parser is None:
            return None
        try:
            from PIL import Image

            pil_rgb = Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
            seg_pil = parser(pil_rgb, size=(512, 512), mode="mouth_chin")
            if seg_pil is None:
                return None
            seg_u8 = np.array(seg_pil.resize((fw, fh), Image.BILINEAR), dtype=np.uint8)
            core_bin = (seg_u8 > 127).astype(np.uint8)
            if int(np.count_nonzero(core_bin)) < 25:
                return None
            # Làm mềm viền ngoài gọn bằng GaussianBlur kernel 9-13, giữ sắc nét tuyệt đối vùng môi/răng
            k = max(9, min(13, int(feather_ksize) | 1))
            alpha = cv2.GaussianBlur(core_bin.astype(np.float32), (k, k), 0)
            alpha[core_bin > 0] = 1.0
            # Bảo vệ viền hộp (nhất là đáy cằm) để không bao giờ lộ đường cắt vuông
            guard = 5
            if fh > guard * 2 and fw > guard * 2:
                ramp = np.linspace(0.0, 1.0, guard, dtype=np.float32)
                alpha[:guard, :] *= ramp[:, None]
                alpha[-guard:, :] *= ramp[::-1, None]
                alpha[:, :guard] *= ramp[None, :]
                alpha[:, -guard:] *= ramp[None, ::-1]
            alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
            # Cứng bảo vệ 20% đáy hộp vùng cằm/hàm/cổ gốc (chỉ giữ lõi môi nếu môi nằm sát dưới)
            bottom_protect = max(guard, int(round(fh * 0.20)))
            protect_mask = np.zeros_like(alpha, dtype=bool)
            protect_mask[-bottom_protect:, :] = True
            alpha[protect_mask & (core_bin == 0)] = 0.0
            if len(self._mouth_parse_cache) < 400:
                self._mouth_parse_cache[idx] = alpha
            return alpha
        except Exception:
            return None

    def _step_speech_state(self, rms: float, force_lip: bool) -> tuple[bool, float]:
        """
        Điều khiển trạng thái nói/im lặng:
        - Khi đang nói (speaking=True): tăng mượt alpha (0.5 -> 1.0) tránh bật đột ngột.
        - Khi im lặng (speaking=False, rms dưới ngưỡng): cross-fade mượt về khung miệng gốc của video
          trong silence_fade_frames frame (không để AI tự vẽ miệng lúc nghỉ).
        """
        speaking = bool(force_lip) or (rms >= self.silence_rms_threshold)
        if speaking:
            self._speech_alpha = 1.0 if force_lip else min(1.0, self._speech_alpha + 0.5)
        elif self._speech_alpha > 0.0:
            self._speech_alpha = max(0.0, self._speech_alpha - (1.0 / float(self.silence_fade_frames)))
            if self._speech_alpha <= 0.01:
                self._speech_alpha = 0.0
                self._last_fade_pred = None
                # Tự đưa cử động về trạng thái nghỉ tự nhiên (idle) khi nói xong
                if self.motion_stride > self._idle_stride:
                    self.motion_stride = self._idle_stride
                    self._active_audiotype = 1
        return speaking, self._speech_alpha

    def _step_speech_alpha(self, rms: float, force_lip: bool) -> float:
        _, alpha = self._step_speech_state(rms, force_lip)
        return alpha

    def _blend_lower_face(
        self,
        frame: np.ndarray,
        pred_face: np.ndarray,
        box: tuple[int, int, int, int],
        *,
        frame_idx: int | None = None,
        custom_mask: np.ndarray | None = None,
        mouth_center_y_ratio: float = 0.72,
        mouth_rx_ratio: float = 0.27,
        mouth_ry_ratio: float = 0.145,
        top_cut_ratio: float = 0.55,
        bottom_cut_ratio: float = 0.82,
        feather_ratio: float = 0.055,
        unsharp_strength: float = 0.40,
        detail_unsharp: float = 0.0,
        suppress_magenta: bool = False,
        blend_scale: float = 1.0,
    ) -> np.ndarray:
        """
        Dán ngược vùng miệng/cằm sắc nét lên frame gốc:
        1. Phóng to bằng cv2.INTER_LANCZOS4 giữ chi tiết răng & viền môi.
        2. Mặt nạ động bám sát môi + cằm (BiSeNet FaceParsing + GaussianBlur 11-15),
           giữ nguyên 100% mắt, mũi và hai má gốc.
        3. Khớp màu da & ánh sáng tự động trong không gian CIE-LAB trên vành da hòa trộn.
        4. Tăng nét cục bộ riêng ô vùng miệng (detailEnhance nhẹ + Thresholded Y-Unsharp Mask).
        5. Hòa trộn viền mượt (hoặc tùy chọn Poisson Blending cv2.seamlessClone).
        """
        y1, y2, x1, x2 = box
        fh, fw = y2 - y1, x2 - x1
        if fh <= 2 or fw <= 2:
            return frame
        roi = frame[y1:y2, x1:x2]

        # 1. Phóng to vùng miệng bằng cv2.INTER_LANCZOS4 giữ tối đa chi tiết viền môi và răng
        if pred_face.shape[0] != fh or pred_face.shape[1] != fw:
            resized_u8 = cv2.resize(pred_face, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
        else:
            resized_u8 = pred_face.copy()

        # Xác định vùng crop miệng để chỉ chạy làm nét tập trung vùng miệng-cằm
        cx = int(round(fw * 0.50))
        cy = int(round(fh * mouth_center_y_ratio))
        ax = max(6, int(round(fw * mouth_rx_ratio)))
        ay = max(6, int(round(fh * mouth_ry_ratio)))
        my1 = max(0, cy - int(ay * 1.40))
        my2 = min(fh, cy + int(ay * 1.45))
        mx1 = max(0, cx - int(ax * 1.35))
        mx2 = min(fw, cx + int(ax * 1.35))

        # 2. Tùy chọn GFPGAN riêng vùng miệng (nếu được cài đặt & bật trong config.yaml)
        resized_u8 = enhance_face_roi(resized_u8, mouth_box=(my1, my2, mx1, mx2))

        # 3. Khử ám tím nhẹ CHỈ dành cho Wav2Lip trong khoang miệng tối (không làm xỉn màu son/môi)
        if suppress_magenta:
            res_f = resized_u8.astype(np.float32)
            b, g, r = res_f[:, :, 0], res_f[:, :, 1], res_f[:, :, 2]
            dark_mouth = np.clip((105.0 - g) / 45.0, 0.0, 1.0)
            magenta = np.maximum(0.0, np.minimum(b, r) - g)
            w_mag = np.clip((magenta - 5.0) / 14.0, 0.0, 1.0) * dark_mouth
            res_f[:, :, 0] = np.clip(b - magenta * (0.85 * w_mag), 0.0, 255.0)
            res_f[:, :, 2] = np.clip(r - magenta * (0.25 * w_mag), 0.0, 255.0)
            resized_u8 = np.clip(res_f, 0.0, 255.0).astype(np.uint8)

        # 4. Mặt nạ động bám sát môi + cằm dưới (BiSeNet FaceParsing -> GaussianBlur kernel 11-15)
        feather_px = max(4, int(round(min(fh, fw) * feather_ratio)))
        mask_2d = None
        if custom_mask is not None:
            if custom_mask.shape[:2] != (fh, fw):
                mask_2d = cv2.resize(custom_mask.astype(np.float32), (fw, fh), interpolation=cv2.INTER_LINEAR)
            else:
                mask_2d = custom_mask.astype(np.float32, copy=False)
            mask_2d = np.clip(mask_2d, 0.0, 1.0)
        elif frame_idx is not None:
            mask_2d = self.get_mouth_chin_mask(frame_idx, roi, feather_ksize=11)

        if mask_2d is None:
            bot_cut = max(top_cut_ratio + 0.08, min(0.95, float(bottom_cut_ratio)))
            cache_key = (fh, fw, cx, cy, ax, ay, int(round(fh * top_cut_ratio)), int(round(fh * bot_cut)), feather_px)
            mask_2d = self._mask_cache.get(cache_key)
            if mask_2d is None:
                core = np.zeros((fh, fw), dtype=np.uint8)
                cv2.ellipse(core, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
                if top_cut_ratio > 0.0:
                    core[:int(round(fh * top_cut_ratio)), :] = 0
                # Bảo vệ viền cằm gốc (~18-20% đáy bbox), giữ 100% môi trên + răng + môi dưới ở alpha=1.0
                core[int(round(fh * bot_cut)):, :] = 0
                k = 9
                mask_2d = cv2.GaussianBlur(core.astype(np.float32) / 255.0, (k, k), 0)
                mask_2d[core > 127] = 1.0
                if fh > 10 and fw > 10:
                    ramp = np.linspace(0.0, 1.0, 5, dtype=np.float32)
                    mask_2d[:5, :] *= ramp[:, None]
                    mask_2d[-5:, :] *= ramp[::-1, None]
                    mask_2d[:, :5] *= ramp[None, :]
                    mask_2d[:, -5:] *= ramp[None, ::-1]
                mask_2d = np.clip(mask_2d, 0.0, 1.0).astype(np.float32)
                if len(self._mask_cache) < 64:
                    self._mask_cache[cache_key] = mask_2d

        # 5. Khớp màu da & ánh sáng tự động trong không gian CIE-LAB dựa trên vành da quanh môi
        ring = (mask_2d > 0.04) & (mask_2d < 0.90)
        resized_u8 = apply_lab_color_transfer(resized_u8, roi, ring)

        # 6. Làm nét riêng ô vùng miệng (detailEnhance nhẹ + Thresholded Y-Unsharp Mask chống nhiễu hạt)
        sharp = enhance_mouth_roi_cv(
            resized_u8,
            mouth_box=(my1, my2, mx1, mx2),
            strength=max(0.35, float(unsharp_strength) + float(detail_unsharp)),
            threshold=4.0,
            detail_weight=0.18,
        )

        # 7. Hòa trộn vùng miệng: mặc định outer-only Gaussian feather; tùy chọn Poisson Blending (cv2.seamlessClone)
        blend_mode = str((CONFIG.get("avatar", {}) or {}).get("blend_mode") or "feather").strip().lower()
        if blend_mode == "poisson" and blend_scale >= 0.95:
            p_mask = (mask_2d > 0.35).astype(np.uint8) * 255
            ys, xs = np.where(p_mask > 0)
            if ys.size > 40:
                H_img, W_img = frame.shape[:2]
                px1, px2 = int(x1 + xs.min()), int(x1 + xs.max())
                py1, py2 = int(y1 + ys.min()), int(y1 + ys.max())
                if px1 >= 2 and py1 >= 2 and px2 <= W_img - 3 and py2 <= H_img - 3:
                    try:
                        cloned = cv2.seamlessClone(sharp, roi.copy(), p_mask, (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2)), cv2.NORMAL_CLONE)
                        frame[y1:y2, x1:x2] = cloned
                        return frame
                    except Exception:
                        pass

        alpha = np.clip(mask_2d * float(blend_scale), 0.0, 1.0)[..., None]
        blended = sharp.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        frame[y1:y2, x1:x2] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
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
            frame[my1:my2 + shift, mx1:mx2] = cv2.resize(
                roi,
                (mx2 - mx1, (my2 - my1) + shift),
                interpolation=cv2.INTER_CUBIC,
            )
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
