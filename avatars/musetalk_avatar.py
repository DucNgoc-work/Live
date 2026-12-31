import os
import pickle
import time
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from avatars.musetalk.utils.blending import get_image_blending
from registry import AVATAR_REGISTRY
from utils.avatar_prep import coords_sha1
from utils.logger import get_logger
from utils.device import on_gpu_thread

try:
    from config import CONFIG
except Exception:
    CONFIG = {}

logger = get_logger("MuseTalkAvatar")

# Phiên bản hộp mặt (pad_b=0.08) để latents.pt luôn khớp tọa độ chuẩn MuseTalk V1.0
LATENTS_VERSION = 3
# Giải mã vùng nửa dưới (20x26 latents, dư 32px ngữ cảnh trên y=128) -> ổn định >=25 FPS trên RTX 3050, không lộ vệt nối
LAT_ROW0, LAT_COL0, LAT_COL1 = 12, 3, 29


@AVATAR_REGISTRY.register("musetalk")
class MuseTalkAvatar(BaseAvatar):
    _gpu_attrs = ("vae", "unet", "pe", "whisper", "timesteps", "_latents_vram", "_latent_cache")

    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 256):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="musetalk", fps=fps, img_size=256)
        mt_cfg = ((CONFIG.get("avatar", {}) if isinstance(CONFIG, dict) else {}) or {}).get("musetalk", {}) or {}
        self.sharpen_amount = float(np.clip(mt_cfg.get("unsharp_strength", 0.40), 0.0, 1.2))
        self.detail_unsharp = float(np.clip(mt_cfg.get("detail_unsharp", 0.20), 0.0, 0.6))
        self.temporal_smooth = float(np.clip(mt_cfg.get("temporal_smooth", 0.08), 0.0, 0.45))
        self.vae_fp32 = bool(mt_cfg.get("vae_fp32", False))
        self.vae = None
        self.unet = None
        self.pe = None
        self.whisper = None
        self.timesteps = None
        self._latent_cache: dict[int, torch.Tensor] = {}
        self._latents_vram: torch.Tensor | None = None
        self._native_mt: bool = False
        self._force_legacy: bool = False
        self.coords_mt: list[tuple[int, int, int, int]] = []
        self.mask_coords: list[list[int]] = []
        self.mt_masks: list[np.ndarray] = []
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.batch_size = self._choose_batch_size()
        self._avg_ms_per_frame = 95.0 if self.device == "cuda" else 600.0
        self._timing_samples = 0
        self.load_model()

    def _choose_batch_size(self) -> int:
        env_bs = os.getenv("MUSETALK_BATCH_SIZE", "").strip()
        if env_bs.isdigit():
            return max(1, min(16, int(env_bs)))
        if self.device != "cuda" or not torch.cuda.is_available():
            return 1
        try:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
            # Trên RTX 3050 8GB: bs=4 tối ưu (~95ms/f), bs=8 tràn VRAM xuống RAM hệ thống (~1000ms/f)
            return 8 if total_gb > 10.5 else 4
        except Exception:
            return 4

    def _try_load_native_mt(self) -> bool:
        """Ưu tiên đọc bộ căn chỉnh GỐC của MuseTalk (coords_mt.pkl, mask/, mask_coords.pkl, latents_mt.pt)."""
        c_path = os.path.join(self.avatar_dir, "coords_mt.pkl")
        mc_path = os.path.join(self.avatar_dir, "mask_coords.pkl")
        m_dir = os.path.join(self.avatar_dir, "mask")
        l_path = os.path.join(self.avatar_dir, "latents_mt.pt")
        if not (os.path.isfile(c_path) and os.path.isfile(mc_path) and os.path.isdir(m_dir) and os.path.isfile(l_path)):
            return False
        try:
            with open(c_path, "rb") as f:
                coords_mt = pickle.load(f)
            with open(mc_path, "rb") as f:
                mask_coords = pickle.load(f)
            n = len(self.frames)
            if len(coords_mt) != n or len(mask_coords) != n:
                return False
            masks = []
            for i in range(n):
                mp = os.path.join(m_dir, f"{i:05d}.png")
                if not os.path.isfile(mp):
                    return False
                m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if m is None:
                    return False
                masks.append(m)
            blob = torch.load(l_path, map_location="cpu", weights_only=False)
            lat_tensor = blob.get("latents") if isinstance(blob, dict) else blob
            if not isinstance(lat_tensor, torch.Tensor) or lat_tensor.shape[0] != n:
                return False
            self.coords_mt = [tuple(int(v) for v in b) for b in coords_mt]
            self.mask_coords = [list(int(v) for v in b) for b in mask_coords]
            self.mt_masks = masks
            self._latents_vram = lat_tensor.to(device=self.device, dtype=self.dtype, non_blocking=False).contiguous()
            self._native_mt = True
            logger.info(
                f"Đã nạp bộ MuseTalk NATIVE (landmark[29] y=0.50, expand=1.5): {n} khung, "
                f"box0={self.coords_mt[0]}, latents_mt.pt ({self.dtype}) trên {self.device.upper()}"
            )
            return True
        except Exception as exc:
            logger.warning(f"Không nạp được bộ native MuseTalk ({exc}) -> fallback coords.json.")
            self._native_mt = False
            return False

    def _load_precomputed_latents(self):
        if not self._force_legacy and self._try_load_native_mt():
            return
        latents_path = os.path.join(self.avatar_dir, "latents.pt")
        if not os.path.isfile(latents_path):
            logger.warning(
                f"Chưa có {latents_path} -> tạo một lần từ {len(self.frames)} khung hình (khoảng nửa phút)."
            )
            self._build_latents(latents_path)
            return
        try:
            t0 = time.perf_counter()
            blob = torch.load(latents_path, map_location="cpu", weights_only=False)
            if isinstance(blob, dict):
                lat_tensor = blob.get("latents")
                n_saved = int(blob.get("num_frames", -1))
                saved_sha = str(blob.get("coords_sha1", ""))
                box_ver = int(blob.get("box_version", 1))
            elif isinstance(blob, list):
                lat_tensor = torch.cat(blob, dim=0)
                n_saved = int(lat_tensor.shape[0])
                saved_sha = ""
                box_ver = 1
            else:
                lat_tensor = blob
                n_saved = int(lat_tensor.shape[0]) if hasattr(lat_tensor, "shape") else -1
                saved_sha = ""
                box_ver = 1

            cur_sha = coords_sha1(self.coords)
            if not isinstance(lat_tensor, torch.Tensor) or lat_tensor.ndim != 4:
                logger.warning(f"{latents_path} không đúng định dạng [N, 8, 32, 32] -> tạo lại.")
                self._build_latents(latents_path)
                return
            if box_ver != LATENTS_VERSION:
                logger.warning(
                    f"{latents_path} box_version={box_ver} != {LATENTS_VERSION} -> tạo lại theo khung đệm cằm mới."
                )
                self._build_latents(latents_path)
                return
            if n_saved != len(self.frames) or lat_tensor.shape[0] != len(self.frames):
                logger.warning(
                    f"{latents_path} có {lat_tensor.shape[0]} khung != {len(self.frames)} frames -> tạo lại."
                )
                self._build_latents(latents_path)
                return
            if saved_sha and cur_sha and saved_sha != cur_sha:
                logger.warning(f"{latents_path} lệch coords_sha1 so với coords.json -> tạo lại.")
                self._build_latents(latents_path)
                return

            self._latents_vram = lat_tensor.to(device=self.device, dtype=self.dtype, non_blocking=False).contiguous()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mb = self._latents_vram.numel() * self._latents_vram.element_size() / (1024.0 * 1024.0)
            logger.info(
                f"Đã nạp sẵn latents.pt {tuple(self._latents_vram.shape)} ({self.dtype}, {mb:.2f} MB) "
                f"lên {self.device.upper()} trong {elapsed_ms:.1f}ms"
            )
        except Exception as exc:
            logger.warning(f"Lỗi nạp {latents_path} ({exc}) -> fallback cache động.")
            self._latents_vram = None

    @torch.inference_mode()
    def _build_latents(self, path: str):
        """Tiền tính latents cho nhân vật chưa có (hoặc đã đổi khung hình/hộp mặt) rồi lưu lại."""
        lat = torch.cat([self._get_latent_for_frame(i) for i in range(len(self.frames))], dim=0)
        self._latent_cache = {}
        self._latents_vram = lat.contiguous()
        try:
            torch.save(
                {
                    "latents": lat.cpu().to(torch.float16),
                    "num_frames": len(self.frames),
                    "fps": self.fps,
                    "img_size": 256,
                    "dtype": "float16",
                    "coords_sha1": coords_sha1(self.coords),
                    "box_version": LATENTS_VERSION,
                },
                path + ".tmp",
            )
            os.replace(path + ".tmp", path)
            logger.info(f"Đã lưu {path} ({len(self.frames)} khung)")
        except OSError as exc:
            logger.warning(f"Không ghi được {path}: {exc}")

    def load_model(self):
        unet_candidates = [
            (
                os.path.join("models", "musetalk", "musetalkV15", "musetalk.json"),
                os.path.join("models", "musetalk", "musetalkV15", "unet.pth"),
            ),
            (
                os.path.join("models", "musetalk", "musetalk", "musetalk.json"),
                os.path.join("models", "musetalk", "musetalk", "pytorch_model.bin"),
            ),
            (
                os.path.join("models", "musetalk", "musetalk.json"),
                os.path.join("models", "musetalk", "pytorch_model.bin"),
            ),
        ]
        unet_cfg, unet_bin = unet_candidates[0]
        for cfg_p, bin_p in unet_candidates:
            if os.path.isfile(cfg_p) and os.path.isfile(bin_p):
                unet_cfg, unet_bin = cfg_p, bin_p
                break

        vae_dir = os.path.join("models", "sd-vae-ft-mse")
        # Audio2Feature dùng HuggingFace WhisperModel -> cần THƯ MỤC openai/whisper-tiny
        whisper_dir = os.path.join("models", "whisper-tiny")

        missing = [p for p in (unet_cfg, unet_bin, vae_dir, whisper_dir) if not os.path.exists(p)]
        if missing:
            logger.warning(f"MuseTalk thiếu trọng số: {missing} -> dùng chế độ đồng bộ miệng dự phòng.")
            return

        try:
            from avatars.musetalk.models.vae import VAE
            from avatars.musetalk.models.unet import UNet, PositionalEncoding
            from avatars.musetalk.whisper.audio2feature import Audio2Feature

            use_vae_fp16 = self.device == "cuda" and not self.vae_fp32
            self.vae = VAE(model_path=vae_dir, use_float16=use_vae_fp16)
            self.unet = UNet(unet_config=unet_cfg, model_path=unet_bin, use_float16=(self.device == "cuda"))
            self.pe = PositionalEncoding(d_model=384).to(self.device)
            if self.device == "cuda":
                if use_vae_fp16:
                    self.vae.vae = self.vae.vae.half().to(self.device)
                else:
                    self.vae.vae = self.vae.vae.float().to(self.device)
                self.unet.model = self.unet.model.half().to(self.device)
                self.pe = self.pe.half()

            self.vae.vae.eval()
            self.unet.model.eval()
            self.pe.eval()

            self.whisper = Audio2Feature(model_path=whisper_dir)
            self.timesteps = torch.tensor([0], device=self.device)
            self._load_precomputed_latents()

            # Warmup FP16 batch trên GPU để tránh khựng câu đầu tiên
            if self.device == "cuda" and torch.cuda.is_available():
                try:
                    silent = np.zeros((50, 384), dtype=np.float32)
                    for _ in range(3):
                        self.infer_batch_preds([0] * self.batch_size, [silent] * self.batch_size)
                    torch.cuda.synchronize()
                except Exception as w_exc:
                    logger.warning(f"Warmup MuseTalk thất bại ({w_exc}).")

            logger.info(
                f"Đã nạp MuseTalk (fp16={self.device == 'cuda'}, bs={self.batch_size}, "
                f"latents_vram={self._latents_vram is not None}) thành công trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.error(f"Lỗi nạp MuseTalk ({exc}) -> dùng chế độ đồng bộ miệng dự phòng.")
            self.vae = self.unet = self.pe = self.whisper = None

    def _get_latent_for_frame(self, idx: int) -> torch.Tensor:
        if self._latents_vram is not None and 0 <= idx < self._latents_vram.shape[0]:
            return self._latents_vram[idx : idx + 1]
        cached = self._latent_cache.get(idx)
        if cached is not None:
            return cached
        frame = self.frames[idx]
        y1, y2, x1, x2 = self.get_face_yxyx(idx, frame.shape[:2])
        face_bgr = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        lat = self.vae.get_latents_for_unet(face_bgr).to(device=self.device, dtype=self.dtype)
        self._latent_cache[idx] = lat
        return lat

    @on_gpu_thread
    def extract_audio_chunks(self, pcm_16k: np.ndarray, n_frames: int, offset_ms: float = 0.0) -> list[np.ndarray]:
        """Trích đặc trưng Whisper 1 lần cho cả câu nói (nhanh ~1ms/khung).
        Đệm 80ms ở đầu để cửa sổ [left=2, right=2] của Audio2Feature căn giữa đúng khung hình k."""
        if self.whisper is None or n_frames <= 0:
            return []
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []
        # Audio2Feature.get_sliced_feature lấy [vid_idx*2 .. vid_idx*2 + 10) -> lệch sớm 5 bước (100ms).
        # Đệm 1280 mẫu (80ms) ở đầu để tâm cửa sổ nằm sát mốc thời gian khung k.
        pad_lead = 1280 - int(round(offset_ms * 16.0))
        padded = np.concatenate([np.zeros(max(0, pad_lead), dtype=np.float32), arr[max(0, -pad_lead):]])

        # Whisper có giới hạn cửa sổ 30s; cắt lát 25s nếu câu rất dài
        seg_len = 25 * 16000
        if padded.size <= 28 * 16000:
            feat = self.whisper.audio2feat(padded)
            need_50hz = int(np.ceil((n_frames + 8) * 50.0 / float(self.fps)))
            if feat.shape[0] > need_50hz:
                feat = feat[:need_50hz]
        else:
            feats = []
            for start_s in range(0, padded.size, seg_len):
                seg = padded[start_s : start_s + seg_len]
                valid_50hz = max(1, int(round(seg.size * 50.0 / 16000.0)))
                f_seg = self.whisper.audio2feat(seg)[:valid_50hz]
                feats.append(f_seg)
            feat = np.concatenate(feats, axis=0)

        return self.whisper.feature2chunks(
            feature_array=feat,
            fps=self.fps,
            batch_size=n_frames,
            start=0,
        )

    @on_gpu_thread
    @torch.inference_mode()
    def infer_batch_preds(
        self,
        frame_indices: list[int],
        aud_chunks: list[np.ndarray],
        ref_indices: list[int] | None = None,
    ) -> list[np.ndarray]:
        """Suy luận MuseTalk FP16 theo batch từ latents VRAM -> trả về list ảnh mặt 256x256 BGR."""
        if not frame_indices or not aud_chunks:
            return []
        if self.unet is None or self.vae is None:
            return []
        b = min(len(frame_indices), len(aud_chunks))
        f_idxs = frame_indices[:b]
        a_list = aud_chunks[:b]

        t0 = time.perf_counter()
        if self._latents_vram is not None and max(f_idxs) < self._latents_vram.shape[0] and min(f_idxs) >= 0:
            idx_t = torch.tensor(f_idxs, device=self.device, dtype=torch.long)
            lat_b = self._latents_vram.index_select(0, idx_t)
        else:
            lat_b = torch.cat([self._get_latent_for_frame(i) for i in f_idxs], dim=0)

        if ref_indices:
            ref_b = torch.cat([self._get_latent_for_frame(i) for i in ref_indices[:b]], dim=0)
            lat_b = torch.cat((lat_b[:, :4], ref_b[:, 4:]), dim=1)

        aud_np = np.stack([np.asarray(c, dtype=np.float32) for c in a_list], axis=0)
        aud_t = torch.from_numpy(aud_np).to(device=self.device, dtype=self.dtype)
        aud_t = self.pe(aud_t)

        pred_latents = self.unet.model(lat_b, self.timesteps, encoder_hidden_states=aud_t).sample
        recon = self._decode_lower_face(pred_latents)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_f = elapsed_ms / float(max(1, b))
        # Chỉ cập nhật EMA với batch chuẩn (tránh làm nhiễu bởi 1 lệnh bs=1 lẻ)
        if b >= min(2, self.batch_size) or self._timing_samples == 0:
            clamped = min(per_f, 250.0) if self.device == "cuda" else per_f
            if self._timing_samples == 0:
                self._avg_ms_per_frame = clamped
            else:
                self._avg_ms_per_frame = 0.7 * self._avg_ms_per_frame + 0.3 * clamped
            self._timing_samples += 1

        r0 = LAT_ROW0 * 8
        c0 = 0 if self._native_mt else LAT_COL0 * 8
        c1 = 256 if self._native_mt else LAT_COL1 * 8
        preds = []
        for i, f_idx in enumerate(f_idxs):
            if self._native_mt and 0 <= f_idx < len(self.coords_mt):
                x1, y1, x2, y2 = self.coords_mt[f_idx]
            else:
                y1, y2, x1, x2 = self.get_face_yxyx(f_idx, self.frames[f_idx].shape[:2])
            full = cv2.resize(self.frames[f_idx][y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA)
            full[r0:, c0:c1] = recon[i]
            preds.append(full)
        return preds

    def _decode_lower_face(self, latents: torch.Tensor) -> np.ndarray:
        """Giải mã vùng nửa dưới khuôn mặt (đủ rộng cho mask gốc khi dùng native MuseTalk)."""
        c0 = 0 if self._native_mt else LAT_COL0
        c1 = 32 if self._native_mt else LAT_COL1
        z = latents[:, :, LAT_ROW0:, c0:c1] / self.vae.scaling_factor
        img = self.vae.vae.decode(z.to(self.vae.vae.dtype)).sample
        img = ((img.float() / 2 + 0.5).clamp(0, 1) * 255.0).round().to(torch.uint8)
        return img.flip(1).permute(0, 2, 3, 1).contiguous().cpu().numpy()

    def compose_frame(
        self,
        frame_idx: int,
        pred_bgr: np.ndarray,
        blend_alpha: float = 1.0,
        rms_env: float | None = None,
        motion_frame_idx: int | None = None,
        audiotype: int | None = None,
    ) -> np.ndarray:
        if not self._native_mt or self._force_legacy:
            return super().compose_frame(
                frame_idx, pred_bgr, blend_alpha=blend_alpha,
                rms_env=rms_env, motion_frame_idx=motion_frame_idx, audiotype=audiotype,
            )
        idx = max(0, min(len(self.frames) - 1, int(frame_idx)))
        frame = self.frames[idx].copy()
        alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        if alpha <= 0.005:
            return self._apply_natural_head_motion(
                frame, float(rms_env), idx if motion_frame_idx is None else int(motion_frame_idx), audiotype=audiotype
            ) if rms_env is not None else frame

        face_box = self.coords_mt[idx]
        x1, y1, x2, y2 = face_box
        fw, fh = max(1, x2 - x1), max(1, y2 - y1)
        pred_in = self.face_enhancer.enhance(pred_bgr) if self.face_enhancer.is_neural else pred_bgr
        face_resized = cv2.resize(pred_in, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
        if not self.face_enhancer.is_neural and self.face_enhancer.mode not in ("off", "none"):
            face_resized = self.face_enhancer.enhance_mouth_patch(
                face_resized, None, fw / 256.0, self.sharpen_amount, self.detail_unsharp,
                self.mouth_clahe_clip, 0.0, threshold=3.0,
            )
        mask_arr = self.mt_masks[idx]
        if alpha < 0.999:
            mask_arr = np.clip(mask_arr.astype(np.float32) * alpha + 0.5, 0, 255).astype(np.uint8)
        out = get_image_blending(frame, face_resized, face_box, mask_arr, self.mask_coords[idx])
        if rms_env is not None:
            m_idx = idx if motion_frame_idx is None else int(motion_frame_idx)
            out = self._apply_natural_head_motion(out, float(rms_env), m_idx, audiotype=audiotype)
        return out

    @property
    def model(self):
        return self.unet.model if self.unet is not None else None

    @property
    def audio_feat(self):
        return self.whisper

    @property
    def ready(self) -> bool:
        return self.unet is not None and self.vae is not None and self.whisper is not None

    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        return self._frame_from_window(audio_chunk, force_lip)
