import hashlib
import json
import os
import cv2
import numpy as np
import torch
from PIL import Image
from avatars.base_avatar import BaseAvatar, build_outer_feather_mask
from config import CONFIG
from registry import AVATAR_REGISTRY
from utils.logger import get_logger

logger = get_logger("MuseTalkAvatar")


@AVATAR_REGISTRY.register("musetalk")
class MuseTalkAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 256):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="musetalk", fps=fps, img_size=256)
        mt_cfg = (CONFIG.get("avatar", {}) or {}).get("musetalk", {}) or {}
        self.audio_padding_left = max(0, int(mt_cfg.get("audio_padding_length_left", 2)))
        self.audio_padding_right = max(0, int(mt_cfg.get("audio_padding_length_right", 2)))
        self.extra_margin = max(0, int(mt_cfg.get("extra_margin", 10)))
        self.batch_size = max(1, int(mt_cfg.get("batch_size", 4)))
        self.use_fp16 = (self.device == "cuda") and bool(mt_cfg.get("use_fp16", True))
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        self.use_face_parsing = bool(mt_cfg.get("use_face_parsing", True))
        self.parsing_mode = str(mt_cfg.get("parsing_mode", "jaw") or "jaw").strip().lower()
        self.unsharp_strength = float(mt_cfg.get("unsharp_strength", 0.30))
        self.temporal_smooth = max(0.0, min(0.35, float(mt_cfg.get("temporal_smooth", 0.0))))

        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True

        self.vae = None
        self.unet = None
        self.pe = None
        self.whisper = None
        self.face_parser = None
        self.timesteps = None
        self._prev_pred: np.ndarray | None = None
        self._latent_cache: dict[int, torch.Tensor] = {}
        self._parsing_mask_cache: dict[int, np.ndarray] = {}
        self._mask_dir = ""
        self._cache_limit = 400
        self.load_model()
        self._load_prepared()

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
        whisper_dir = os.path.join("models", "whisper")
        whisper_ok = os.path.isdir(whisper_dir) and (
            os.path.isfile(os.path.join(whisper_dir, "model.safetensors"))
            or os.path.isfile(os.path.join(whisper_dir, "pytorch_model.bin"))
        )

        missing = [p for p in (unet_cfg, unet_bin, vae_dir) if not os.path.exists(p)]
        if not whisper_ok:
            missing.append(whisper_dir)
        if missing:
            logger.warning(f"MuseTalk thiếu trọng số: {missing}")
            return

        try:
            from avatars.musetalk.models.vae import VAE
            from avatars.musetalk.models.unet import UNet, PositionalEncoding
            from avatars.musetalk.whisper.audio2feature import Audio2Feature

            self.vae = VAE(model_path=vae_dir, use_float16=self.use_fp16)
            self.unet = UNet(
                unet_config=unet_cfg,
                model_path=unet_bin,
                use_float16=self.use_fp16,
                device=self.device,
            )
            self.pe = PositionalEncoding(d_model=384).to(self.device)
            if self.use_fp16:
                self.pe = self.pe.half()
            self.whisper = Audio2Feature(model_path=whisper_dir)
            self.timesteps = torch.tensor([0], device=self.device)

            # Nạp BiSeNet FaceParsing nếu có sẵn trọng số để mặt nạ bám sát đường hàm/cằm không lộ khung ghép
            if self.use_face_parsing:
                bisenet_pth = os.path.join("models", "face-parse-bisent", "79999_iter.pth")
                resnet_pth = os.path.join("models", "face-parse-bisent", "resnet18-5c106cde.pth")
                if os.path.isfile(bisenet_pth) and os.path.isfile(resnet_pth):
                    try:
                        from avatars.musetalk.utils.face_parsing import FaceParsing

                        self.face_parser = FaceParsing()
                        logger.info(f"MuseTalk đã bật FaceParsing (BiSeNet, mode={self.parsing_mode}) + bộ nhớ đệm mặt nạ.")
                    except Exception as fp_exc:
                        logger.warning(f"Không nạp được FaceParsing ({fp_exc}) -> dùng mặt nạ outer-only feather.")
                        self.face_parser = None

            logger.info(
                f"Đã nạp MuseTalk ({os.path.basename(os.path.dirname(unet_bin))}, fp16={self.use_fp16}, "
                f"pad=[{self.audio_padding_left},{self.audio_padding_right}], batch={self.batch_size}) "
                f"trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.error(f"Lỗi nạp MuseTalk ({exc})")
            self.vae = self.unet = self.pe = self.whisper = None

    def prepared_signature(self) -> str:
        """Đổi tọa độ, lề cằm, kiểu mặt nạ hay số khung thì dữ liệu trong musetalk/ hết hiệu lực."""
        raw = json.dumps([self.coords, self.extra_margin, self.parsing_mode, len(self.frames)], separators=(",", ":"))
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _load_prepared(self) -> None:
        """Dùng latents.pt và mask/ do musetalk/genavatar.py dựng sẵn; thiếu hoặc cũ thì tính dần lúc chạy."""
        folder = os.path.join(self.avatar_dir, "musetalk")
        meta_path = os.path.join(folder, "meta.json")
        if self.vae is None or not os.path.isfile(meta_path):
            return
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("signature") != self.prepared_signature():
                logger.warning(f"Dữ liệu MuseTalk của '{self.avatar_id}' đã cũ, chạy lại scripts/prepare_all_7_musetalk_gpu.py")
                return
            latents = torch.load(os.path.join(folder, "latents.pt"), map_location="cpu", weights_only=True)
            self._latent_cache = {i: latents[i : i + 1].to(self.device, self.dtype) for i in range(latents.shape[0])}
            if meta.get("masks"):
                self._mask_dir = os.path.join(folder, "mask")
            logger.info(f"MuseTalk dùng {latents.shape[0]} latent dựng sẵn của '{self.avatar_id}'")
        except Exception as exc:
            self._latent_cache = {}
            logger.warning(f"Không đọc được dữ liệu MuseTalk dựng sẵn ({exc}), sẽ tính lúc chạy.")

    def _get_face_parsing_mask(self, idx: int, roi_bgr: np.ndarray) -> np.ndarray | None:
        """
        Tạo mặt nạ bám sát vùng hàm/cằm/môi bằng FaceParsing (cache theo idx -> tốn 0ms sau vòng lặp đầu)
        và chỉ feather phần viền ngoài (outer-only cosine feather) để vùng môi/răng luôn 100% sắc nét.
        """
        cached = self._parsing_mask_cache.get(idx)
        fh, fw = roi_bgr.shape[:2]
        if cached is not None and cached.shape[:2] == (fh, fw):
            return cached
        if self._mask_dir:
            ready = cv2.imread(os.path.join(self._mask_dir, f"{idx:05d}.png"), cv2.IMREAD_GRAYSCALE)
            if ready is not None and ready.shape[:2] == (fh, fw):
                mask_f32 = ready.astype(np.float32) / 255.0
                if len(self._parsing_mask_cache) < self._cache_limit:
                    self._parsing_mask_cache[idx] = mask_f32
                return mask_f32
        if self.face_parser is None:
            return None
        try:
            pil_rgb = Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
            seg_pil = self.face_parser(pil_rgb, mode=self.parsing_mode)
            if seg_pil is None:
                return None
            seg_u8 = np.array(seg_pil.resize((fw, fh), Image.BILINEAR), dtype=np.uint8)
            # Giữ nguyên 100% vùng mắt & sống mũi gốc (nửa trên mặt)
            seg_u8[:int(round(fh * 0.52)), :] = 0
            # Đảm bảo vùng lõi môi/răng luôn nằm chắc trong core mask (=255)
            cv2.ellipse(
                seg_u8,
                (int(round(fw * 0.50)), int(round(fh * 0.76))),
                (max(6, int(round(fw * 0.25))), max(6, int(round(fh * 0.14)))),
                0,
                0,
                360,
                255,
                -1,
            )
            feather_px = max(5, int(round(min(fh, fw) * 0.065)))
            mask_f32 = build_outer_feather_mask(seg_u8, feather_px=feather_px, edge_guard_px=4)
            if len(self._parsing_mask_cache) < self._cache_limit:
                self._parsing_mask_cache[idx] = mask_f32
            return mask_f32
        except Exception:
            return None

    def _get_musetalk_box(self, idx: int, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """coords_musetalk.json + extra_margin dưới cằm (chuẩn v1.5); chưa có thì dùng khung cả mặt + 8% đáy."""
        if os.path.basename(self.coords_file) == "coords_musetalk.json":
            return self.get_face_yxyx(idx, frame_shape, pads=(0, self.extra_margin, 0, 0))
        return self.get_face_yxyx(idx, frame_shape, add_default_bottom_pad=True)

    def _get_cached_latent(self, idx: int, frame: np.ndarray, box: tuple[int, int, int, int]) -> torch.Tensor:
        input_latent = self._latent_cache.get(idx)
        if input_latent is None:
            y1, y2, x1, x2 = box
            face_bgr = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            input_latent = self.vae.get_latents_for_unet(face_bgr).to(device=self.device, dtype=self.dtype)
            if len(self._latent_cache) < self._cache_limit:
                self._latent_cache[idx] = input_latent
        return input_latent

    def _extract_whisper_chunk(self, audio_16k: np.ndarray) -> np.ndarray | None:
        """
        Trích xuất cửa sổ Whisper căn đúng TÂM t_target (200ms trong cửa sổ đối xứng 400ms)
        với audio_padding_length_left / audio_padding_length_right cấu hình trong config.yaml.
        """
        aud_feat = self.whisper.audio2feat(audio_16k)
        # Tâm cửa sổ 400ms luôn ở 0.20s -> vid_idx = 0.20 * fps (VD: 5 ở 25fps -> center_idx = 10 @ 50Hz)
        center_vid_idx = 0.20 * float(self.fps)
        aud_chunks = self.whisper.feature2chunks(
            feature_array=aud_feat,
            fps=self.fps,
            batch_size=1,
            audio_feat_length=[self.audio_padding_left, self.audio_padding_right],
            start=center_vid_idx,
        )
        if not aud_chunks:
            return None
        return np.asarray(aud_chunks[0], dtype=np.float32)

    @torch.no_grad()
    def render_batch(self, audio_windows_48k: list[np.ndarray]) -> list[np.ndarray]:
        """Suy luận theo lô (batch_size + fp16) để tối ưu thông lượng >= 25 FPS khi có GPU."""
        if not audio_windows_48k:
            return []
        if self.unet is None or self.vae is None or self.whisper is None or len(audio_windows_48k) == 1:
            return [self.get_frame(w, force_lip=True) for w in audio_windows_48k]

        results: list[np.ndarray] = []
        bs = max(1, self.batch_size)
        for i in range(0, len(audio_windows_48k), bs):
            sub_windows = audio_windows_48k[i : i + bs]
            latents_list = []
            aud_list = []
            meta_list = []
            for w in sub_windows:
                idx, frame = self.next_base_frame()
                rms = self.update_audio_48k(w)
                alpha = self._step_speech_alpha(rms, rms >= self.silence_rms_threshold)
                box = self._get_musetalk_box(idx, frame.shape[:2])
                aud_chunk = self._extract_whisper_chunk(self.audio_16k) if alpha > 0.01 else None
                if aud_chunk is None:
                    meta_list.append((idx, frame, box, 0.0, False))
                    continue
                latents_list.append(self._get_cached_latent(idx, frame, box))
                aud_list.append(aud_chunk)
                meta_list.append((idx, frame, box, alpha, True))

            recon_list = []
            if latents_list:
                lat_b = torch.cat(latents_list, dim=0)
                aud_b = torch.from_numpy(np.stack(aud_list, axis=0)).to(device=self.device, dtype=self.dtype)
                aud_b = self.pe(aud_b)
                t_b = self.timesteps.expand(lat_b.shape[0])
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred_lat = self.unet.model(lat_b, t_b, encoder_hidden_states=aud_b).sample
                else:
                    pred_lat = self.unet.model(lat_b, t_b, encoder_hidden_states=aud_b).sample
                recon_list = list(self.vae.decode_latents(pred_lat))

            r_ptr = 0
            for idx, frame, box, alpha, ran in meta_list:
                if not ran:
                    results.append(frame)
                    continue
                pred_bgr = np.ascontiguousarray(recon_list[r_ptr], dtype=np.uint8)
                r_ptr += 1
                y1, y2, x1, x2 = box
                fp_mask = self._get_face_parsing_mask(idx, frame[y1:y2, x1:x2])
                results.append(
                    self._blend_lower_face(
                        frame,
                        pred_bgr,
                        box,
                        custom_mask=fp_mask,
                        mouth_center_y_ratio=0.76,
                        mouth_rx_ratio=0.28,
                        mouth_ry_ratio=0.16,
                        top_cut_ratio=0.53,
                        feather_ratio=0.065,
                        unsharp_strength=self.unsharp_strength,
                        suppress_magenta=False,
                        blend_scale=alpha,
                    )
                )
        return results

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.unet is None or self.vae is None or self.whisper is None:
            return frame

        speaking, alpha = self._step_speech_state(rms, force_lip)
        if alpha <= 0.01:
            self._prev_pred = None
            return frame

        try:
            box = self._get_musetalk_box(idx, frame.shape[:2])
            y1, y2, x1, x2 = box

            if not speaking and self._last_fade_pred is not None:
                pred_bgr = self._last_fade_pred
            else:
                input_latent = self._get_cached_latent(idx, frame, box)

                aud_chunk = self._extract_whisper_chunk(self.audio_16k)
                if aud_chunk is None:
                    return frame
                aud_t = torch.from_numpy(aud_chunk).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                aud_t = self.pe(aud_t)

                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred_latents = self.unet.model(input_latent, self.timesteps, encoder_hidden_states=aud_t).sample
                else:
                    pred_latents = self.unet.model(input_latent, self.timesteps, encoder_hidden_states=aud_t).sample

                recon = self.vae.decode_latents(pred_latents)
                pred_bgr = recon[0] if isinstance(recon, (list, tuple, np.ndarray)) else recon
                pred_bgr = np.ascontiguousarray(pred_bgr, dtype=np.uint8)

                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred_bgr.shape:
                    pred_bgr = cv2.addWeighted(pred_bgr, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred_bgr.copy()
                self._last_fade_pred = pred_bgr

            fp_mask = self._get_face_parsing_mask(idx, frame[y1:y2, x1:x2])
            return self._blend_lower_face(
                frame,
                pred_bgr,
                box,
                custom_mask=fp_mask,
                mouth_center_y_ratio=0.76,
                mouth_rx_ratio=0.28,
                mouth_ry_ratio=0.16,
                top_cut_ratio=0.53,
                feather_ratio=0.065,
                unsharp_strength=self.unsharp_strength,
                suppress_magenta=False,
                blend_scale=alpha,
            )
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận MuseTalk, giữ khung gốc: {exc}")
            return frame
