import os
import time
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from registry import AVATAR_REGISTRY
from utils.avatar_prep import coords_sha1
from utils.logger import get_logger

logger = get_logger("MuseTalkAvatar")


@AVATAR_REGISTRY.register("musetalk")
class MuseTalkAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 256):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="musetalk", fps=fps, img_size=256)
        self.vae = None
        self.unet = None
        self.pe = None
        self.whisper = None
        self.timesteps = None
        self._latent_cache: dict[int, torch.Tensor] = {}
        self._latents_vram: torch.Tensor | None = None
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

    def get_estimated_ms_per_frame(self) -> float:
        return float(self._avg_ms_per_frame)

    def _load_precomputed_latents(self):
        latents_path = os.path.join(self.avatar_dir, "latents.pt")
        if not os.path.isfile(latents_path):
            logger.warning(
                f"Chưa có {latents_path} -> sẽ encode VAE và cache trên RAM/VRAM khi chạy. "
                f"(Chạy: python -m avatars.musetalk.genavatar --avatar_id {self.avatar_id})"
            )
            return
        try:
            t0 = time.perf_counter()
            blob = torch.load(latents_path, map_location="cpu", weights_only=False)
            if isinstance(blob, dict):
                lat_tensor = blob.get("latents")
                n_saved = int(blob.get("num_frames", -1))
                saved_sha = str(blob.get("coords_sha1", ""))
            elif isinstance(blob, list):
                lat_tensor = torch.cat(blob, dim=0)
                n_saved = int(lat_tensor.shape[0])
                saved_sha = ""
            else:
                lat_tensor = blob
                n_saved = int(lat_tensor.shape[0]) if hasattr(lat_tensor, "shape") else -1
                saved_sha = ""

            cur_sha = coords_sha1(self.coords)
            if not isinstance(lat_tensor, torch.Tensor) or lat_tensor.ndim != 4:
                logger.warning(f"{latents_path} không đúng định dạng [N, 8, 32, 32] -> bỏ qua.")
                return
            if n_saved != len(self.frames) or lat_tensor.shape[0] != len(self.frames):
                logger.warning(
                    f"{latents_path} có {lat_tensor.shape[0]} khung != {len(self.frames)} frames -> bỏ qua."
                )
                return
            if saved_sha and cur_sha and saved_sha != cur_sha:
                logger.warning(f"{latents_path} lệch coords_sha1 so với coords.json -> bỏ qua.")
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

            if self.device == "cuda" and torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

            self.vae = VAE(model_path=vae_dir, use_float16=(self.device == "cuda"))
            self.unet = UNet(unet_config=unet_cfg, model_path=unet_bin, use_float16=(self.device == "cuda"))
            self.pe = PositionalEncoding(d_model=384).to(self.device)
            if self.device == "cuda":
                self.vae.vae = self.vae.vae.half().to(self.device)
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
                    wb = min(self.batch_size, 4)
                    lat_w = (
                        self._latents_vram[:wb]
                        if (self._latents_vram is not None and self._latents_vram.shape[0] >= wb)
                        else torch.zeros((wb, 8, 32, 32), device=self.device, dtype=self.dtype)
                    )
                    aud_w = self.pe(torch.zeros((wb, 50, 384), device=self.device, dtype=self.dtype))
                    with torch.inference_mode():
                        p_w = self.unet.model(lat_w, self.timesteps, encoder_hidden_states=aud_w).sample
                        _ = self.vae.decode_latents(p_w)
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

    def extract_whisper_chunks(self, pcm_16k: np.ndarray, n_frames: int) -> list[np.ndarray]:
        """Trích đặc trưng Whisper 1 lần cho cả câu nói (nhanh ~1ms/khung).
        Đệm 80ms ở đầu để cửa sổ [left=2, right=2] của Audio2Feature căn giữa đúng khung hình k."""
        if self.whisper is None or n_frames <= 0:
            return []
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []
        # Audio2Feature.get_sliced_feature lấy [vid_idx*2 .. vid_idx*2 + 10) -> lệch sớm 5 bước (100ms).
        # Đệm 1280 mẫu (80ms) ở đầu để tâm cửa sổ nằm sát mốc thời gian khung k.
        pad_lead = 1280
        padded = np.concatenate([np.zeros(pad_lead, dtype=np.float32), arr])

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

    @torch.inference_mode()
    def infer_batch_preds(
        self,
        frame_indices: list[int],
        aud_chunks: list[np.ndarray],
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

        aud_np = np.stack([np.asarray(c, dtype=np.float32) for c in a_list], axis=0)
        aud_t = torch.from_numpy(aud_np).to(device=self.device, dtype=self.dtype)
        aud_t = self.pe(aud_t)

        pred_latents = self.unet.model(lat_b, self.timesteps, encoder_hidden_states=aud_t).sample
        recon = self.vae.decode_latents(pred_latents)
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

        return [np.ascontiguousarray(recon[i]) for i in range(b)]

    def compose_frame(self, frame_idx: int, pred_bgr: np.ndarray, blend_alpha: float = 1.0) -> np.ndarray:
        """Ghép ảnh mặt MuseTalk (256x256 BGR) vào khung nền frame_idx với mask mượt & blend_alpha."""
        safe_idx = max(0, min(len(self.frames) - 1, int(frame_idx)))
        frame = self.frames[safe_idx].copy()
        box = self.get_face_yxyx(safe_idx, frame.shape[:2])
        return self._blend_lower_face(frame, pred_bgr, box, frame_idx=safe_idx, blend_alpha=blend_alpha)

    @torch.inference_mode()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.unet is None or self.vae is None or self.whisper is None:
            return self._audio_reactive_mouth(frame, idx, rms)
        if audio_chunk is None or (not force_lip and rms < 0.010):
            self.audio_16k[:] = 0.0
            return frame

        try:
            box = self.get_face_yxyx(idx, frame.shape[:2])
            input_latent = self._get_latent_for_frame(idx)

            aud_feat = self.whisper.audio2feat(self.audio_16k)
            # Cửa sổ 400ms căn giữa tại t=0.30s -> chỉ số Whisper 50Hz tại tâm = 15
            center_50hz = 15 if len(self.audio_16k) == 6400 else max(5, len(self.audio_16k) // 320 - 5)
            start = max(0, int(round((center_50hz - 5) * self.fps / 50.0)))
            aud_chunks = self.whisper.feature2chunks(feature_array=aud_feat, fps=self.fps, batch_size=1, start=start)
            if not aud_chunks:
                return frame
            aud_t = torch.from_numpy(np.asarray(aud_chunks[-1], dtype=np.float32)).unsqueeze(0).to(device=self.device, dtype=self.dtype)
            aud_t = self.pe(aud_t)

            pred_latents = self.unet.model(input_latent, self.timesteps, encoder_hidden_states=aud_t).sample
            recon = self.vae.decode_latents(pred_latents)
            pred_bgr = recon[0] if isinstance(recon, (list, tuple, np.ndarray)) else recon
            return self._blend_lower_face(frame, pred_bgr, box, frame_idx=idx, blend_alpha=1.0)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận MuseTalk -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
