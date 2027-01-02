from abc import ABC, abstractmethod
import glob
import json
import os
import threading
import cv2
import numpy as np
from config import CONFIG, get_gesture_speed
from avatars.face_landmarks import GEO_FILE, GEO_SIZE, GEO_VERSION, geometry_square, smooth_zero_phase
from avatars.coords import load_coords
from avatars.frame_store import FrameStore
from utils.avatar_profiles import get_profile
from utils.device import MODEL_BUILD_LOCK, auto_batch_size, get_device, release_vram
from utils.face_enhancer import SentenceEnhancer
from utils.logger import get_logger
from avatars.face_enhancer import (
    apply_lab_color_transfer,
    face_only_weight,
    lip_color_stats,
    match_local_skin,
    shift_lip_color,
    enhance_face_roi,
    enhance_mouth_roi_cv,
    get_shared_face_parser,
    restore_skin_texture,
    suppress_mouth_purple,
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


_LIP_NETS: dict[tuple, object] = {}
_LIP_NETS_LOCK = threading.Lock()


def shared_lip_nets(key: tuple, load):
    """
    Mạng khẩu hình dùng chung cho mọi nhân vật, chỉ giữ đúng một bộ (key = tên model + tệp trọng số + thiết bị).
    Đổi sang model khác thì bỏ bộ cũ và trả VRAM trước khi nạp bộ mới.
    """
    with _LIP_NETS_LOCK:
        nets = _LIP_NETS.get(key)
        if nets is None:
            _LIP_NETS.clear()
            release_vram()
            with MODEL_BUILD_LOCK:
                nets = _LIP_NETS[key] = load()
        return nets


def release_lip_nets(keep: str = "") -> None:
    """Bỏ bộ mạng đang giữ, trừ khi nó thuộc model `keep`."""
    with _LIP_NETS_LOCK:
        for key in [k for k in _LIP_NETS if k[0] != keep]:
            del _LIP_NETS[key]


def release_other_models(keep: str) -> None:
    """
    Trước khi nạp model khác: các phiên cũ không còn kết nối Live (chỉ dựng .mp4 hoặc đã ngắt) vẫn giữ avatar của model
    trước nên VRAM không được trả, card 8GB đầy là mỗi câu chậm đi nhiều lần. Bỏ avatar đó ra, câu kế tiếp tự nạp lại.
    """
    from server.session_manager import session_manager

    for sess in session_manager.list_sessions():
        if sess.get("pc") is not None:
            continue
        av = getattr(sess.get("video_track"), "avatar", None) or sess.get("avatar")
        if av is not None and getattr(av, "model_name", keep) != keep:
            sess["avatar"] = sess["video_track"] = None
    release_lip_nets(keep=keep)
    release_vram()


def stable_range(geo: dict) -> tuple[int, int] | None:
    """Đoạn 45-130 khung êm nhất: |góc nghiêng| <= 8 độ, ít khung cười rộng hở răng, đầu ít xoay và ít đổi cỡ. None nếu không có."""
    roll, opened, (turn, _, wide) = geo["roll"], geo["mouth_open"], geo["mouth"].T
    box = geo["coords"].astype(np.float32)
    size, cx = box[:, 2] / np.median(box[:, 2]), (box[:, 0] + box[:, 2] * 0.5) / np.median(box[:, 2])
    grin = (wide > np.percentile(wide, 70)) & (opened > 0.045)
    best, n = None, len(roll)
    for length in range(45, 131, 5):
        for s in range(5, n - 5 - length):
            k = slice(s, s + length)
            if np.abs(roll[k]).max() > 8.0:
                continue
            cost = (np.ptp(roll[k]) + np.abs(roll[k]).mean()) / 8.0 + 1.5 * grin[k].mean() + 4.0 * np.ptp(size[k]) + np.ptp(turn[k]) / 6.0 + 40.0 * np.abs(np.diff(cx[k])).mean() - length / 60.0
            if best is None or cost < best[0]:
                best = (float(cost), s, s + length - 1)
    return best[1:] if best else None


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

        self.frames = FrameStore()
        self.coords_file = ""
        self.coords: list[list[int]] = []
        self.landmark_coords: list[tuple[int, int, int, int]] = []  # (x1, y1, x2, y2) từ coords_ultralight.json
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
        self._mask_cache: dict[tuple, np.ndarray] = {}
        self._mouth_parse_cache: dict[int, np.ndarray] = {}
        self.profile = get_profile(avatar_id)
        self._precomputed_mouth_masks: np.ndarray | None = None
        self._precomputed_lip_masks: np.ndarray | None = None
        self.face_rolls: list[float] = []  # Góc nghiêng đầu (độ) theo từng khung, từ face_roll.json
        self.active_mask_mode: str = "elliptical_blending"
        self._ema_box: np.ndarray | None = None
        self._idle_stride: int = 1
        self._active_audiotype: int = 1
        self.motion_stride: int = 1  # Điều khiển bởi POST /set_audiotype (0=đứng yên, 1=bình thường, 2=sôi động)
        self._idle_closed_indices: list[int] = []
        self._poster: np.ndarray | None = None
        self._sentence_path: list[int] = []
        self._lip_ref: np.ndarray | None = None
        self._lip_ref_ready = False
        self._lip_delta: np.ndarray | None = None
        self.sentence_enhancer = SentenceEnhancer()
        self.affine_align = bool((CONFIG.get("avatar", {}) or {}).get("affine_align", True))
        self._geo: dict[str, np.ndarray] | None = None  # face_geometry.npz (avatars/face_landmarks.py)
        self._geo_maps_cache: dict[int, np.ndarray] = {}
        self._closed_ref: int | None = None
        self._speech_ref: int | None = None
        self._loop: tuple[int, int] | None = None
        self._quiet_edges: tuple[float, float] = (9.0, 9.0)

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
                self.frames.append_file(p)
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

        if len(self.frames) == 0:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, f"Thieu video: {self.avatar_id}", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            self.frames.append(blank)

        try:
            if self.model_name == "ultralight":
                ul_boxes, self.coords_file = load_coords(self.avatar_dir, "ultralight")
                self.landmark_coords = [(x, y, x + w, y + h) for x, y, w, h in ul_boxes]
                self.coords, _ = load_coords(self.avatar_dir, "wav2lip")  # checkpoint cũ train trên khung cả mặt
            else:
                self.coords, self.coords_file = load_coords(self.avatar_dir, self.model_name)
        except Exception as exc:
            logger.warning(f"[{self.model_name}] '{self.avatar_id}': không đọc được tọa độ khuôn mặt: {exc}")

        masks_npz = os.path.join(self.avatar_dir, "mouth_masks.npz")
        # Mặt nạ tính theo hộp mặt Wav2Lip (coords.json + pads) nên chỉ Wav2Lip được dùng
        if self.model_name == "wav2lip" and os.path.isfile(masks_npz):
            try:
                data = np.load(masks_npz)
                if "masks" in data and data["masks"].ndim == 3 and data["masks"].shape[0] > 0:
                    mask_pads = [int(v) for v in data["pads"]] if "pads" in data.files else [0, 10, 0, 0]
                    masks = data["masks"].astype(np.uint8, copy=False)
                    if "lips" in data and data["lips"].shape == masks.shape:
                        from avatars.wav2lip.mouth_masks import masks_from_lips

                        masks, lips = masks_from_lips(data["lips"].astype(np.uint8), self.coords, mask_pads, self.profile, self._nose_tips())
                        self._precomputed_lip_masks = lips
                    self._precomputed_mouth_masks = masks
                    self.active_mask_mode = str(data["mode"]) if "mode" in data else "face_parsing_precomputed"
                    logger.info(
                        f"[{self.model_name}] Nạp {len(self._precomputed_mouth_masks)} mặt nạ BiSeNet precomputed từ {masks_npz} (preset {self.profile['mask_preset']})"
                    )
            except Exception as exc:
                logger.warning(f"[{self.model_name}] Bỏ qua mouth_masks.npz lỗi ({exc}) -> dùng mặt nạ elip mềm.")

        roll_path = os.path.join(self.avatar_dir, "face_roll.json")
        if os.path.isfile(roll_path):
            try:
                with open(roll_path, "r", encoding="utf-8") as f:
                    rolls = json.load(f)
                if isinstance(rolls, list) and len(rolls) == len(self.frames):
                    self.face_rolls = [float(v) for v in smooth_zero_phase(rolls)]
            except Exception as exc:
                logger.warning(f"Không đọc được {roll_path}: {exc}")
        self._load_geometry()

        if len(self.frames) > 1 and self.coords and len(self.coords) != len(self.frames):
            logger.warning(
                f"[{self.model_name}] '{self.avatar_id}' lệch số lượng: {len(self.frames)} khung hình nhưng {len(self.coords)} tọa độ."
            )

    def _load_geometry(self) -> None:
        """Góc nghiêng, vùng mặt và vùng môi từng khung do scripts/precompute_mouth_masks.py dựng sẵn bằng BiSeNet."""
        path = os.path.join(self.avatar_dir, GEO_FILE)
        if not os.path.isfile(path):
            logger.warning(f"[{self.model_name}] '{self.avatar_id}' chưa có {GEO_FILE} -> python scripts/precompute_mouth_masks.py --geometry {self.avatar_id}")
            return
        try:
            with np.load(path) as data:
                geo = {k: data[k] for k in data.files}
            boxes, _ = load_coords(self.avatar_dir, "wav2lip")
            if int(geo["version"]) != GEO_VERSION or len(geo["roll"]) != len(self.frames) or not np.array_equal(geo["coords"], np.asarray(boxes)):
                raise ValueError("không khớp số khung hoặc tọa độ hiện tại, cần dựng lại")
            self._geo = geo
            self.face_rolls = [float(v) for v in geo["roll"]]
            r = np.abs(geo["roll"])
            logger.info(f"[{self.model_name}] '{self.avatar_id}' góc nghiêng đầu trung bình {r.mean():.2f} độ, lớn nhất {r.max():.2f} độ, căn thẳng mặt: {'bật' if self.affine_align else 'tắt'}")
        except Exception as exc:
            self._geo = None
            logger.warning(f"[{self.model_name}] Bỏ qua {path}: {exc}")

    def roll_deg(self, idx: int) -> float:
        """Góc cần xoay để hai mắt nằm ngang trước khi đưa vào model; 0 nếu tắt căn thẳng."""
        roll = self.face_rolls[idx] if self.affine_align and 0 <= idx < len(self.face_rolls) else 0.0
        return roll if abs(roll) >= 0.05 else 0.0

    def upright_crop(self, frame: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Cắt hộp (y1, y2, x1, x2) sau khi xoay thẳng quanh tâm hộp, giữ nguyên độ phân giải gốc."""
        y1, y2, x1, x2 = box
        roll = self.roll_deg(idx)
        if not roll:
            return frame[y1:y2, x1:x2]
        m = cv2.getRotationMatrix2D(((x1 + x2 - 1) * 0.5, (y1 + y2 - 1) * 0.5), roll, 1.0)
        m[:, 2] -= (x1, y1)
        return cv2.warpAffine(frame, m, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def tilt_back(self, face: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Ngược với upright_crop: phóng ảnh model về cỡ hộp rồi xoay trả đúng góc nghiêng thật."""
        y1, y2, x1, x2 = box
        fw, fh = x2 - x1, y2 - y1
        roll = self.roll_deg(idx)
        if not roll:
            return face
        sx, sy = fw / face.shape[1], fh / face.shape[0]
        m = cv2.getRotationMatrix2D(((fw - 1) * 0.5, (fh - 1) * 0.5), -roll, 1.0)
        m = m @ np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])  # gộp phóng và xoay vào một lần lấy mẫu để đỡ mờ
        return cv2.warpAffine(face, m, (fw, fh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

    def closed_reference(self) -> int | None:
        """
        Khung khép môi, mặt thẳng nhất của nhân vật, làm ảnh tham chiếu cho model. Đưa chính khung đang cười hở răng vào
        thì model chép luôn hàm răng đó, im lặng cũng không khép miệng. None nếu chưa có dữ liệu hoặc không có khung khép môi.
        """
        if self._closed_ref is None:
            self._closed_ref = -1
            picked = int(self.profile["closed_reference_frame"])  # chọn tay khi khung tự chọn vẫn làm MuseTalk vẽ hở răng lúc lặng
            if 0 <= picked < len(self.frames):
                self._closed_ref = picked
            elif self._geo is not None:
                g = self._geo
                shut = np.flatnonzero(g["mouth_open"] <= 0.004)
                if shut.size:
                    wide, nose = g["mouth"][:, 2], g["nose_y"]
                    cost = np.abs(g["roll"][shut] - np.median(g["roll"])) / 5.0 + np.abs(nose[shut] - np.median(nose)) / 4.0 + np.abs(wide[shut] - np.median(wide[shut])) / 6.0
                    self._closed_ref = int(shut[np.argmin(cost)])
        return self._closed_ref if self._closed_ref >= 0 else None

    def speech_reference(self) -> int | None:
        """
        Khung đang nói bình thường (miệng hé vừa, không cười kéo khóe), làm ảnh tham chiếu lúc có tiếng. Ảnh tham chiếu cười khép môi
        làm MuseTalk chỉ hé miệng, còn ảnh cười hở răng thì bị chép nguyên nụ cười. None nếu chưa có face_geometry.npz.
        """
        if self._speech_ref is None:
            self._speech_ref = -1
            picked = int(self.profile["speech_reference_frame"])
            if 0 <= picked < len(self.frames):
                self._speech_ref = picked
            elif self._geo is not None:
                g = self._geo
                lo, hi = self._loop_window()
                wide, nose, turn = g["mouth"][:, 2], g["nose_y"], g["mouth"][:, 0]
                cost = (np.abs(g["roll"] - np.median(g["roll"][lo : hi + 1])) / 5.0 + np.abs(nose - np.median(nose)) / 4.0 + np.abs(turn - np.median(turn)) / 3.0
                        + np.abs(wide - np.percentile(wide, 30)) / 3.0 + np.abs(g["mouth_open"] - 0.05) / 0.015)
                self._speech_ref = int(np.argmin(cost))
        return self._speech_ref if self._speech_ref >= 0 else None

    def _geo_maps(self, idx: int) -> np.ndarray:
        """
        Ba bản đồ uint8 [GEO_SIZE, GEO_SIZE, 3] của khung idx trong ô vuông quanh mặt:
          0  mặt nạ giải phẫu: dưới đầu mũi, ôm theo đường hàm, không ra tóc, cổ, nền
          1  vùng môi và răng gốc
          2  255 = da hai bên cánh mũi (mốc màu, ánh sáng), 128 = phần còn lại của khuôn mặt, 0 = ngoài mặt
        """
        cached = self._geo_maps_cache.get(idx)
        if cached is not None:
            return cached
        g, c = self._geo, GEO_SIZE / 2.0 - 0.5
        lips = g["lips"][idx]
        face = cv2.morphologyEx(np.maximum(g["face"][idx], lips), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        t = np.radians(float(g["roll"][idx]))
        y, x = np.mgrid[0:GEO_SIZE, 0:GEO_SIZE].astype(np.float32) - c
        u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
        step = lambda z: (lambda q: q * q * (3.0 - 2.0 * q))(np.clip(z, 0.0, 1.0))
        inside = cv2.distanceTransform((face > 127).astype(np.uint8), cv2.DIST_L2, 5)
        nose, (mu, mv, mw) = float(g["nose_y"][idx]), g["mouth"][idx]
        lip_px = lips > 127
        lip_top = float(v[lip_px].min()) if lip_px.any() else mv - 0.25 * mw
        top = step((v - nose - 1.0) / max(2.0, min(6.0, lip_top - nose - 2.0)))
        # Da má do Wav2Lip 96px vẽ ra lem nhem nên chỉ phủ sát miệng; hai model kia giữ da tốt thì phủ rộng cho liền mạch
        reach = 1.02 if self.model_name == "wav2lip" else 1.28
        side = step((reach * mw - np.abs(u - mu)) / (0.38 * mw))
        # Há miệng thì cằm hạ quá đường hàm gốc: nới mặt nạ xuống dưới miệng vài phần trăm khuôn mặt
        jaw = cv2.dilate((face > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) * (v > mv + 0.3 * mw)
        inside = np.maximum(inside, cv2.distanceTransform(np.maximum(jaw.astype(np.uint8), (face > 127).astype(np.uint8)), cv2.DIST_L2, 5) * (v > mv + 0.3 * mw))
        alpha = step((inside - 0.5) / 6.0) * side
        # Môi gốc phải được phủ hết, nếu không răng của video gốc lộ ra ở mép
        alpha = np.maximum(alpha, cv2.GaussianBlur(cv2.dilate(lips, np.ones((9, 9), np.uint8)), (0, 0), 1.2).astype(np.float32) / 255.0) * top
        alpha[cv2.dilate(lips, np.ones((3, 3), np.uint8)) > 127] = 1.0  # hai môi và khoang miệng luôn lấy trọn của model
        ring = (np.abs(v - nose) < 7.0) & (np.abs(u - mu) > 0.62 * mw) & (inside > 5.0)
        zones = np.where(ring, 255, np.where(inside > 3.0, 128, 0))
        out = np.stack([np.round(alpha * 255.0), lips, zones], axis=2).astype(np.uint8)
        self._geo_maps_cache[idx] = out
        return out

    def _geo_in_box(self, idx: int | None, box: tuple[int, int, int, int]) -> np.ndarray | None:
        """Chiếu _geo_maps sang hộp (y1, y2, x1, x2) bất kỳ, [H, W, 3] trong 0..1; None nếu chưa có dữ liệu."""
        if self._geo is None or idx is None or not 0 <= int(idx) < len(self._geo["roll"]):
            return None
        idx = int(idx)
        maps = self._geo_maps(idx)
        n = len(self._geo["roll"])
        # Mặt nạ lấy trung bình với hai khung kề để viền không rung, không trễ pha
        near = self._geo_maps(max(0, idx - 1))[:, :, 0].astype(np.float32) + self._geo_maps(min(n - 1, idx + 1))[:, :, 0]
        src = maps.astype(np.float32)
        src[:, :, 0] = 0.5 * src[:, :, 0] + 0.25 * near
        y1, y2, x1, x2 = box
        sx, sy, side = geometry_square(self._geo["coords"][idx])
        k = side / GEO_SIZE
        m = np.float32([[k, 0, sx - x1 + 0.5 * k - 0.5], [0, k, sy - y1 + 0.5 * k - 0.5]])
        out = cv2.warpAffine(src, m, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR) / 255.0
        # Mờ dần ở mép vùng model vẽ (hộp đã xoay) để không lộ đường cắt
        fh, fw = y2 - y1, x2 - x1
        t = np.radians(self.roll_deg(idx))
        yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
        yy, xx = yy - (fh - 1) * 0.5, xx - (fw - 1) * 0.5
        u, v = np.abs(xx * np.cos(t) + yy * np.sin(t)), np.abs(-xx * np.sin(t) + yy * np.cos(t))
        out[:, :, 0] *= np.clip((fw * 0.5 - u) / (0.05 * fw), 0.0, 1.0) * np.clip((fh * 0.5 - v) / (0.05 * fh), 0.0, 1.0)
        return out

    def _nose_tips(self) -> list[int] | None:
        """Tung độ đầu mũi từng khung: cạnh trên của khung coords_ultralight.json (landmark số 52)."""
        try:
            boxes, _ = load_coords(self.avatar_dir, "ultralight")
            return [int(b[1]) for b in boxes] if len(boxes) == len(self.coords) else None
        except Exception:
            return None

    def _loop_window(self) -> tuple[int, int]:
        """
        Đoạn khung hình ổn định dùng để lặp lúc nói: loop_start, loop_end trong avatar_profiles.json, không có thì tự chọn đoạn
        đầu nghiêng không quá 8 độ, ít cười hở răng, ít lắc và ít phóng to thu nhỏ nhất.
        """
        if self._loop is None:
            n = len(self.frames)
            self._loop = (25, n - 26) if n >= 150 else (0, max(0, n - 1))
            lo, hi = int(self.profile["loop_start"]), int(self.profile["loop_end"])
            if 0 <= lo < hi < n:
                self._loop = (lo, hi)
            elif n >= 150 and self._geo is not None:
                self._loop = stable_range(self._geo) or self._loop
        return self._loop

    def next_base_frame(self) -> tuple[int, np.ndarray]:
        """
        Khung nền kế tiếp theo ping-pong, vị trí giữ liên tục qua các câu.
        Luôn trả nguyên 1 khung gốc: trộn 2 khung lệch nhau vài pixel làm mặt bị bóng đôi và mờ.
        """
        if len(self.frames) <= 1:
            return 0, self.frames[0].copy()
        if self._sentence_path:
            idx = self._sentence_path.pop(0)
            self._frame_pos, self.index = float(idx), idx
            return idx, self.frames[idx].copy()

        lo, hi = self._loop_window()
        pos = max(float(lo), min(float(hi), float(self._frame_pos)))
        idx = int(round(pos))
        if int(self.motion_stride) > 0:
            pos += float(self.direction) * float(get_gesture_speed())
            if pos >= hi:
                pos, self.direction = 2.0 * hi - pos, -1
            elif pos <= lo:
                pos, self.direction = 2.0 * lo - pos, 1
            self._frame_pos = max(float(lo), min(float(hi), pos))
            self.index = int(round(self._frame_pos))
        return idx, self.frames[idx].copy()

    def poster_index(self) -> int:
        self._select_natural_closed_idle_frames()
        lo, hi = self._loop_window()
        return max(lo, min(hi, self._idle_closed_indices[0] if self._idle_closed_indices else lo))

    def session_path(self, start: int, n_frames: int) -> list[int]:
        """
        Khung nền thứ start..start+n-1 của một phiên dài: đi tới đi lui liên tục qua mọi câu, xuất phát từ khung của preview.jpg,
        tăng tốc dần lúc đầu và giảm tốc dần ở hai điểm quay đầu. Chỉ phụ thuộc số thứ tự nên câu nào cũng nối khít câu trước.
        """
        total = len(self.frames)
        if total < 2 or int(self.motion_stride) <= 0:
            return [self.poster_index()] * int(n_frames)
        lo, hi = self._loop_window()
        begin, ramp = self.poster_index(), min(12.0, (total - 1) / 4.0)
        lo, hi = max(0, min(lo, int(begin - ramp / 2.0))), min(total - 1, max(hi, int(np.ceil(begin + ramp / 2.0))))
        span = float(hi - lo)
        up = begin - lo <= hi - begin
        pos0 = float(begin - lo if up else hi - begin)  # đi về phía còn nhiều chỗ hơn
        x0 = pos0 if pos0 >= ramp else float(np.sqrt(max(0.0, 2.0 * ramp * (pos0 - ramp / 2.0))))
        soft = lambda d: np.where(d < ramp, d * d / (2.0 * ramp) + ramp / 2.0, d)
        t = np.arange(int(start), int(start) + int(n_frames), dtype=np.float64)
        dist = np.where(t < ramp, t * t / (2.0 * ramp), t - ramp / 2.0) * float(get_gesture_speed())
        x = np.mod(x0 + dist, 2.0 * span)
        d0 = np.minimum(x, 2.0 * span - x)
        pos = np.where(d0 <= span / 2.0, soft(d0), span - soft(span - d0))
        pos = pos if up else span - pos
        return [int(v) for v in np.clip(np.round(lo + pos), 0, total - 1)]

    def begin_sentence(self, n_frames: int, variant: int = 0, start: int | None = None, quiet_edges: tuple[float, float] = (9.0, 9.0)) -> None:
        """
        quiet_edges: số giây lặng ngay trước và ngay sau đoạn này trong video cuối cùng, để khép miệng liền mạch qua chỗ nối.
        start: vị trí khung đầu câu trong cả phiên (chế độ nạp đủ rồi phát), khung nền khi đó chạy tiếp từ câu trước.
        Không có start (phát từng câu rời):
        Lên sẵn đường đi khung nền cho một câu: xuất phát từ khung của preview.jpg, đi ra rồi quay về đúng khung đó.
        Máy quay trong video gốc tiến gần dần, nên nếu câu dừng ở khung khác thì lúc về ảnh tĩnh hoặc sang câu sau
        (kể cả câu lấy từ cache) hình sẽ nhảy. variant chẵn/lẻ đổi chiều đi để các câu không giống hệt nhau.
        """
        self._sentence_path = []
        self._quiet_edges = quiet_edges
        self._lip_delta = None
        self.sentence_enhancer = SentenceEnhancer(n_frames, 0.5 * self.sentence_timeout(n_frames), background=True)
        n = int(n_frames)
        if start is not None:
            self._sentence_path = self.session_path(int(start), n)
            return
        lo, hi = self._loop_window()
        if n < 2 or hi <= lo or int(self.motion_stride) <= 0:
            return
        start = self.poster_index()
        sign = 1 if int(variant) % 2 == 0 else -1
        room = hi - start if sign > 0 else start - lo
        speed = float(get_gesture_speed())
        if room < min(n * speed / 2.0, 25.0):
            sign = -sign
        span = float(hi - lo)
        path = []
        # Vào, ra và lúc quay đầu đều tăng/giảm tốc dần, để câu dừng lại êm chứ không khựng ở khung cuối
        half = (n - 1) / 2.0
        ramp = max(1.0, min(12.0, half / 2.0))
        for i in range(n):
            t = min(i, n - 1 - i)
            if t < ramp:
                dist = t * t / (2.0 * ramp)
            elif t <= half - ramp:
                dist = t - ramp / 2.0
            else:
                dist = (half - ramp) - (half - t) ** 2 / (2.0 * ramp)
            pos = (start - lo) + sign * speed * dist
            pos = abs(pos) % (2.0 * span)
            path.append(int(round(lo + (2.0 * span - pos if pos > span else pos))))
        self._sentence_path = path

    def unload_nets(self) -> None:
        """Bỏ tham chiếu tới mạng để VRAM được trả lại; gọi load_model() để nạp lại."""
        for name in ("model", "unet", "vae", "pe", "whisper", "face_parser", "audio_feat"):
            if hasattr(self, name):
                setattr(self, name, None)

    def sentence_timeout(self, n_frames: int) -> float:
        """Giới hạn thời gian dựng một câu: 120 giây, riêng model 256x256 trên CPU được 4 giây mỗi khung (tối đa 15 phút)."""
        if int(self.img_size) == 256 and self.device == "cpu":
            return float(min(900, max(120, 4 * int(n_frames))))
        return 120.0

    def end_sentence(self) -> None:
        self._sentence_path = []

    def seek_to_poster(self) -> None:
        """Đưa vòng lặp nền về đúng khung của ảnh tĩnh preview.jpg để câu đầu bắt đầu không bị giật hình."""
        self._select_natural_closed_idle_frames()
        lo, hi = self._loop_window()
        start = self._idle_closed_indices[0] if self._idle_closed_indices else lo
        self._frame_pos = float(max(lo, min(hi, start)))
        self.index = int(self._frame_pos)
        self.direction = -1 if self._frame_pos > (lo + hi) / 2.0 else 1

    def get_poster_frame(self) -> np.ndarray:
        """Ảnh tĩnh lúc nghỉ: preview.jpg nếu cùng kích thước với video, không thì khung gốc ngậm miệng nhất."""
        if self._poster is None:
            poster = cv2.imread(os.path.join(self.avatar_dir, "preview.jpg")) if os.path.isfile(
                os.path.join(self.avatar_dir, "preview.jpg")
            ) else None
            if poster is None or poster.shape != self.frames[0].shape:
                self._select_natural_closed_idle_frames()
                poster = self.frames[self._idle_closed_indices[0] if self._idle_closed_indices else 0]
            self._poster = poster
        return self._poster.copy()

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

        logger.info(
            f"[{self.model_name}] Đã chọn {len(self._idle_closed_indices)} khung hình gốc HD SẮC NÉT "
            f"(ngậm miệng tự nhiên, idx={self._idle_closed_indices[0]}..{self._idle_closed_indices[-1]}) cho idle '{self.avatar_id}'."
        )

    def next_idle_frame(self) -> np.ndarray:
        """Khung hình lúc nghỉ: ảnh tĩnh gốc, KHÔNG bao giờ chạy model khẩu hình lên âm thanh im lặng."""
        return self.get_poster_frame()

    @property
    def muxed_batch_size(self) -> int:
        """Số khung mỗi lô khi dựng .mp4: lấy theo config nếu là số, còn "auto" thì theo VRAM của máy."""
        cfg = CONFIG.get("avatar", {}) or {}
        if self.model_name == "musetalk":
            cfg = cfg.get("musetalk", {}) or {}
        kind = "wav2lip256" if self.model_name == "wav2lip" and int(self.img_size) >= 256 else self.model_name
        return auto_batch_size(kind, cfg.get("batch_size"))

    def warmup(self):
        """Chạy mồi 1 khung hình giả và chọn sẵn khung nghỉ ngậm miệng lúc khởi động."""
        try:
            dummy = (np.sin(2.0 * np.pi * 220.0 * np.arange(19200) / 48000.0) * 10000.0).astype(np.int16)
            saved_idx, saved_pos, saved_dir = self.index, self._frame_pos, self.direction
            self.get_frame(dummy, force_lip=True)
            self.index, self._frame_pos, self.direction = saved_idx, saved_pos, saved_dir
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
        # Dùng mặt nạ đã tính sẵn cho đúng khung này
        if self._precomputed_mouth_masks is not None and len(self._precomputed_mouth_masks) > 0:
            pm = self._precomputed_mouth_masks[max(0, min(len(self._precomputed_mouth_masks) - 1, int(idx)))]
            alpha = cv2.resize(pm, (fw, fh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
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

    def _original_lip_color(self) -> np.ndarray | None:
        """Màu môi thật (LAB): trung vị trên 12 khung rải đều trong vòng lặp nền và khung của preview.jpg."""
        if not self._lip_ref_ready:
            self._lip_ref_ready = True
            if self._geo is not None:
                lo, hi = self._loop_window()
                seen = []
                for idx in sorted({self.poster_index(), *(int(v) for v in np.linspace(lo, hi, 12))}):
                    img = self.frames[idx]
                    x, y, w, h = [int(v) for v in self._geo["coords"][idx]]
                    box = (max(0, y + h // 2), min(img.shape[0], y + h), max(0, x), min(img.shape[1], x + w))
                    stats = lip_color_stats(img[box[0]:box[1], box[2]:box[3]], self._geo_in_box(idx, box)[:, :, 1])
                    if stats:
                        seen.append(stats[0])
                self._lip_ref = np.median(np.stack(seen), axis=0).astype(np.float32) if seen else None
        return self._lip_ref

    def silence_weights(self, pcm: np.ndarray, sample_rate: int, n_frames: int, fps: int = 25) -> np.ndarray:
        """
        Mức khép miệng 0..1 của từng khung: 1 ở giữa khoảng lặng dài hơn 120 ms, chuyển mượt trong khoảng 3-4 khung ở hai đầu.
        Các quãng nghỉ ngắn hơn bên trong lời nói giữ nguyên để không làm mất nhịp môi. Khoảng lặng ở mép đoạn được cộng thêm
        phần lặng của câu kề bên (self._quiet_edges, giây) nên miệng không giật ở chỗ nối hai câu.
        """
        hop = max(1, int(sample_rate // 100))
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if np.issubdtype(np.asarray(pcm).dtype, np.integer):
            x = x / 32768.0
        n = int(np.ceil(n_frames * 100.0 / fps))
        x = np.pad(x, (0, max(0, n * hop - x.size)))[: n * hop].reshape(n, hop)
        rms = np.sqrt((x ** 2).mean(axis=1))
        quiet = rms < max(0.004, 0.06 * float(np.percentile(rms, 90)))
        before, after = (100.0 * float(v) for v in self._quiet_edges)
        depth = np.zeros(n + 1, np.float32)  # giây tính tới mép gần nhất của khoảng lặng
        s = None
        for i in range(n + 1):
            if i < n and quiet[i]:
                s = i if s is None else s
            elif s is not None:
                left, right = before if s == 0 else 0.0, after if i == n else 0.0
                if left + (i - s) + right > 12:
                    k = np.arange(s, i, dtype=np.float32) + 0.5
                    depth[s:i] = np.minimum(k - s + left, i - k + right) / 100.0
                s = None
        mid = np.clip(((np.arange(n_frames) + 0.5) * 100.0 / fps).astype(int), 0, n)
        w = np.clip(depth[mid] / 0.09, 0.0, 1.0)
        return (w * w * (3.0 - 2.0 * w)).astype(np.float32)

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
        bottom_fade: tuple[float, float] | None = None,
        feather_ratio: float = 0.055,
        unsharp_strength: float = 0.40,
        detail_unsharp: float = 0.0,
        suppress_magenta: bool = False,
        enhance_box: tuple[int, int, int, int] | None = None,
        enhance_roll: float = 0.0,
    ) -> np.ndarray:
        """
        Dán vùng miệng do model tạo lên khung gốc:
        1. Phóng to bằng cv2.INTER_LANCZOS4.
        2. Mặt nạ: BiSeNet tính sẵn theo từng khung, hoặc elip mềm nếu chưa có.
        3. Khớp màu CIE-LAB theo vành da quanh miệng (color_strength trong avatar_profiles.json).
        4. Khử ám tím trong khoang miệng/răng (lỗi đặc trưng của Wav2Lip).
        5. Trả lại vân da gốc cho phần da nằm trong mặt nạ để không bị mảng mờ.
        6. Làm nét nhẹ riêng vùng môi/răng rồi hòa trộn, giữ nguyên cằm và hàm gốc.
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

        geo = self._geo_in_box(frame_idx, box)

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

        # 4. Mặt nạ động bám sát môi + cằm dưới (BiSeNet FaceParsing -> GaussianBlur kernel 11-15)
        feather_px = max(4, int(round(min(fh, fw) * feather_ratio)))
        mask_2d = None
        if geo is not None:
            mask_2d = geo[:, :, 0]
        elif custom_mask is not None:
            if custom_mask.shape[:2] != (fh, fw):
                mask_2d = cv2.resize(custom_mask.astype(np.float32), (fw, fh), interpolation=cv2.INTER_LINEAR)
            else:
                mask_2d = custom_mask.astype(np.float32, copy=False)
            mask_2d = np.clip(mask_2d, 0.0, 1.0)
        elif frame_idx is not None:
            mask_2d = self.get_mouth_chin_mask(frame_idx, roi, feather_ksize=11)

        if mask_2d is None:
            bot_cut = max(top_cut_ratio + 0.08, min(0.95, float(bottom_cut_ratio)))
            cache_key = (fh, fw, cx, cy, ax, ay, int(round(fh * top_cut_ratio)), int(round(fh * bot_cut)), feather_px, bottom_fade)
            mask_2d = self._mask_cache.get(cache_key)
            if mask_2d is None:
                core = np.zeros((fh, fw), dtype=np.uint8)
                cv2.ellipse(core, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
                if top_cut_ratio > 0.0:
                    core[:int(round(fh * top_cut_ratio)), :] = 0
                # Bảo vệ viền cằm gốc (~18-20% đáy bbox), giữ 100% môi trên + răng + môi dưới ở alpha=1.0
                core[int(round(fh * bot_cut)):, :] = 0
                k = int(self.profile["feather_kernel"])
                mask_2d = cv2.GaussianBlur(core.astype(np.float32) / 255.0, (k, k), 0)
                mask_2d[core > 127] = 1.0
                if fh > 10 and fw > 10:
                    ramp = np.linspace(0.0, 1.0, 5, dtype=np.float32)
                    mask_2d[:5, :] *= ramp[:, None]
                    mask_2d[-5:, :] *= ramp[::-1, None]
                    mask_2d[:, :5] *= ramp[None, :]
                    mask_2d[:, -5:] *= ramp[None, ::-1]
                if bottom_fade is not None:
                    rows = np.arange(fh, dtype=np.float32) / float(fh)
                    mask_2d *= np.clip((bottom_fade[1] - rows) / max(1e-3, bottom_fade[1] - bottom_fade[0]), 0.0, 1.0)[:, None]
                mask_2d = np.clip(mask_2d, 0.0, 1.0).astype(np.float32)
                if len(self._mask_cache) < 64:
                    self._mask_cache[cache_key] = mask_2d

        # Từ đây chỉ xử lý ô nhỏ chứa mặt nạ (chừa lề cho các bộ lọc mờ), không chạy lọc trên cả khuôn mặt hay cả khung
        lip_mask = geo[:, :, 1] if geo is not None else None
        used_r = np.flatnonzero(mask_2d.max(axis=1) > 0.004)
        used_c = np.flatnonzero(mask_2d.max(axis=0) > 0.004)
        if used_r.size == 0 or used_c.size == 0:
            return frame
        # Hộp cả khuôn mặt cho model làm nét; hộp Ultralight chỉ có nửa dưới nên lấy theo coords
        face_box = enhance_box or box
        if geo is not None:  # cả ba model dùng chung một hộp mặt để ô làm nét luôn đúng tỉ lệ
            gx, gy, gw, gh = [int(v) for v in self._geo["coords"][int(frame_idx)]]
            face_box, enhance_roll = (gy, gy + gh, gx, gx + gw), self.face_rolls[int(frame_idx)]
        margin = 14
        r1, r2 = max(0, min(int(used_r[0]) - margin, int(fh * 0.50))), min(fh, int(used_r[-1]) + 1 + margin)
        c1, c2 = max(0, int(used_c[0]) - margin), min(fw, int(used_c[-1]) + 1 + margin)
        y1, y2, x1, x2 = y1 + r1, y1 + r2, x1 + c1, x1 + c2
        roi, resized_u8, mask_2d = roi[r1:r2, c1:c2], resized_u8[r1:r2, c1:c2], mask_2d[r1:r2, c1:c2]
        my1, my2, mx1, mx2 = my1 - r1, my2 - r1, mx1 - c1, mx2 - c1
        face_w = fw

        # 5. Khớp màu da & ánh sáng trong không gian CIE-LAB, chỉ lấy mẫu ở má trên và cạnh mũi (0.50 -> 0.58 hộp mặt)
        rows_abs = (np.arange(r1, r2) / float(fh))[:, None]
        cols_abs = np.abs(np.arange(c1, c2) / float(fw) - 0.5)[None, :]
        if geo is not None:
            ring = geo[r1:r2, c1:c2, 2] > 0.9
        else:
            ring = (rows_abs >= 0.50) & (rows_abs <= 0.58) & (cols_abs <= 0.36) & (cols_abs >= 0.12)
        mouth_zone = lip_zone = None
        if lip_mask is not None:
            lip_mask = lip_mask[r1:r2, c1:c2]
            lip_c, lip_r = np.flatnonzero(lip_mask.max(axis=0) > 0.3), np.flatnonzero(lip_mask.max(axis=1) > 0.3)
            if lip_c.size and lip_r.size:
                mw, mh = int(lip_c[-1] - lip_c[0]), int(lip_r[-1] - lip_r[0])
                mouth_zone = np.zeros(mask_2d.shape, dtype=np.float32)
                mouth_zone[int(lip_r[0]) + mh // 5 : int(lip_r[-1]) + mh // 2, int(lip_c[0]) + mw // 8 : int(lip_c[-1]) - mw // 8] = 1.0
                mouth_zone = cv2.GaussianBlur(mouth_zone, (0, 0), max(1.5, mw / 20.0))
                # Vùng môi có thể vươn tới khi há miệng: rộng hơn môi gốc, dài thêm xuống dưới
                lip_zone = np.zeros(mask_2d.shape, dtype=np.float32)
                center = (int(lip_c[0]) + mw // 2, int(lip_r[0]) + mh // 2 + int(0.03 * fh))
                cv2.ellipse(lip_zone, center, (int(mw * 0.62), int(max(mh * 0.75, fh * 0.12))), 0, 0, 360, 1.0, -1)
                lip_zone = cv2.GaussianBlur(np.maximum(lip_zone, lip_mask), (0, 0), max(1.5, mw / 25.0))
        resized_u8 = apply_lab_color_transfer(resized_u8, roi, ring, color_strength=float(self.profile["color_strength"]))
        if lip_mask is not None:
            # Tần số thấp (ánh sáng, màu da) lấy từ khung gốc, tần số cao (viền môi, răng) giữ của model
            resized_u8 = match_local_skin(resized_u8, roi, lip_mask, scale=face_w / float(max(1, self.img_size)), luma=0.85, chroma=0.95,
                                          face=geo[r1:r2, c1:c2, 2] if geo is not None else None)
        if suppress_magenta or lip_zone is not None:
            ref_lip = self._original_lip_color() if mouth_zone is not None else None
            # Tỉ lệ vàng/đỏ của môi thật: thấp hơn mức này là viền tím do model sinh ra
            lip_ba = 0.55
            if ref_lip is not None:
                lip_ba = float(np.clip(0.85 * (ref_lip[2] - 128.0) / max(4.0, ref_lip[1] - 128.0), 0.45, 0.95))
            if suppress_magenta:
                resized_u8 = suppress_mouth_purple(resized_u8, ring, mouth_zone, lip_ba)
            stats = lip_color_stats(resized_u8, lip_zone) if ref_lip is not None else None
            if stats is not None:
                # Kéo màu môi của model về màu môi thật, làm mượt theo thời gian để không nhấp nháy
                want = np.clip(ref_lip - stats[0], -16.0, 16.0) * np.array([0.9, 0.9, 0.95], np.float32)
                self._lip_delta = want if self._lip_delta is None else 0.85 * self._lip_delta + 0.15 * want
                resized_u8 = shift_lip_color(resized_u8, lip_zone, self._lip_delta, stats[1])
            if ref_lip is not None:  # Wav2Lip đôi lúc cho môi dưới đỏ rực: không cho rực hơn môi thật của nhân vật
                lab = cv2.cvtColor(resized_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
                cap = ref_lip[1:] + np.array([5.0, 4.0], np.float32)
                over = np.maximum(lab[:, :, 1:] - cap, 0.0)
                if float(over.max()) > 0.0:
                    lab[:, :, 1:] -= 0.85 * over
                    resized_u8 = cv2.cvtColor(np.rint(np.clip(lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2BGR)
        if geo is None and lip_zone is not None and self.profile["mask_preset"] == "natural_jaw":
            mask_2d = mask_2d * face_only_weight(roi, resized_u8, ring, lip_zone)

        if lip_mask is not None:
            resized_u8 = restore_skin_texture(resized_u8, roi, lip_mask, scale=face_w / float(max(1, self.img_size)))

        if lip_zone is not None:
            # Tóc hay nền do model vẽ lấn vào mép hàm thành đốm sẫm: ngoài vùng môi, chỗ nào sáng tối khác hẳn thì giữ khung gốc
            gap = cv2.absdiff(cv2.cvtColor(resized_u8, cv2.COLOR_BGR2GRAY), cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)).astype(np.float32)
            gap = cv2.GaussianBlur(cv2.dilate(gap, np.ones((5, 5), np.uint8)), (0, 0), max(1.5, fw / 120.0))
            near = np.clip(3.0 * cv2.GaussianBlur(lip_zone, (0, 0), max(2.0, 0.05 * fw)), 0.0, 1.0)
            mask_2d = mask_2d * np.maximum(near, np.clip((38.0 - gap) / 16.0, 0.0, 1.0))

        # Model làm nét chạy sau khi ghép nên ở đây chỉ giữ rất ít unsharp để không thành hai lớp viền
        enhancing = self.sentence_enhancer.prepare(frame, face_box)
        # 6. Làm nét riêng vùng miệng; bán kính theo hệ số phóng to vì ảnh 96px phóng 3 lần bị mờ ở bán kính lớn hơn 1px
        sharp = enhance_mouth_roi_cv(
            resized_u8,
            mouth_box=(my1, my2, mx1, mx2),
            strength=(float(unsharp_strength) + float(detail_unsharp)) * (0.2 if enhancing else 1.0),
            threshold=1.5,
            detail_weight=0.0,
            sigma=float(np.clip(1.0 * face_w / float(max(1, self.img_size)), 1.0, 4.0)),
        )

        # 7. Hòa trộn vùng miệng: mặc định outer-only Gaussian feather; tùy chọn Poisson Blending (cv2.seamlessClone)
        blend_mode = str((CONFIG.get("avatar", {}) or {}).get("blend_mode") or "feather").strip().lower()
        if blend_mode == "poisson":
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
                        if enhancing:
                            self.sentence_enhancer.restore(frame, face_box, (y1, y2, x1, x2), mask_2d, enhance_roll)
                        return frame
                    except Exception:
                        pass

        alpha = np.clip(mask_2d, 0.0, 1.0)[..., None]
        blended = sharp.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        frame[y1:y2, x1:x2] = np.rint(np.clip(blended, 0.0, 255.0)).astype(np.uint8)
        if enhancing:
            self.sentence_enhancer.restore(frame, face_box, (y1, y2, x1, x2), alpha[..., 0], enhance_roll)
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
