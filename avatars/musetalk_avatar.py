import hashlib
import json
import os
import time
import cv2
import numpy as np
import torch
from PIL import Image
from avatars.base_avatar import BaseAvatar, build_outer_feather_mask, shared_lip_nets
from avatars.musetalk.weights import find_weights
from config import CONFIG
from registry import AVATAR_REGISTRY
from utils.audio import level_speech, to_float16k
from utils.device import auto_batch_size, run_split_on_oom
from utils.face_enhancer import log_model
from utils.logger import get_logger

logger = get_logger("MuseTalkAvatar")

AUDIO_GAIN = 1.5  # hệ số nhấn đặc trưng Whisper so với im lặng
OPEN_GAIN = 1.6   # khe miệng rộng thêm bao nhiêu lần khi đang mở


@AVATAR_REGISTRY.register("musetalk")
class MuseTalkAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 256):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="musetalk", fps=fps, img_size=256)
        mt_cfg = (CONFIG.get("avatar", {}) or {}).get("musetalk", {}) or {}
        self.audio_padding_left = max(0, int(mt_cfg.get("audio_padding_length_left", 2)))
        self.audio_padding_right = max(0, int(mt_cfg.get("audio_padding_length_right", 2)))
        self.extra_margin = max(0, int(mt_cfg.get("extra_margin", 10)))
        self.batch_size = auto_batch_size("musetalk", mt_cfg.get("batch_size"))
        self.use_fp16 = (self.device == "cuda") and bool(mt_cfg.get("use_fp16", True))
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        self.use_face_parsing = bool(mt_cfg.get("use_face_parsing", True))
        self.parsing_mode = str(mt_cfg.get("parsing_mode", "jaw") or "jaw").strip().lower()
        self.unsharp_strength = float(mt_cfg.get("unsharp_strength", 0.30))
        self.temporal_smooth = max(0.0, min(0.35, float(mt_cfg.get("temporal_smooth", 0.0))))

        self._in_muxed_sentence: bool = False
        self.last_timing: dict[str, float] = {}
        self.last_lip_diffs: list[float] = []
        self.checkpoint_path = ""

        self.model = None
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
        self._quiet_feat: np.ndarray | None = None
        self._speech_latent: torch.Tensor | None = None
        self._cache_limit = 400
        self.load_model()
        self._load_prepared()

    def load_model(self):
        found = find_weights()
        if found["missing"]:
            logger.warning(f"MuseTalk thiếu trọng số: {found['missing']}")
            return
        unet_bin = str(found["unet"])
        self.checkpoint_path = unet_bin
        if not found["v15"]:
            self.extra_margin = 0  # lề dưới cằm chỉ có ở bản V1.5

        def _load():
            from avatars.musetalk.models.unet import PositionalEncoding, UNet
            from avatars.musetalk.models.vae import VAE
            from avatars.musetalk.whisper.audio2feature import Audio2Feature

            vae = VAE(model_path=str(found["vae"]), use_float16=self.use_fp16)
            unet = UNet(unet_config=str(found["config"]), model_path=unet_bin, use_float16=self.use_fp16, device=self.device)
            pe = PositionalEncoding(d_model=384).to(self.device, self.dtype)
            whisper = Audio2Feature(model_path=str(found["whisper"]), final_norm=found["v15"])
            # BiSeNet cho mặt nạ bám sát đường hàm/cằm, không lộ khung ghép
            parser = None
            if self.use_face_parsing and found["parsing"]:
                try:
                    from avatars.musetalk.utils.face_parsing import FaceParsing

                    parser = FaceParsing()
                except Exception as exc:
                    logger.warning(f"Không nạp được FaceParsing ({exc}) -> dùng mặt nạ elip mềm.")
            return vae, unet, pe, whisper, parser

        try:
            key = ("musetalk", os.path.abspath(unet_bin), os.path.getmtime(unet_bin), self.device, self.use_fp16)
            self.vae, self.unet, self.pe, self.whisper, self.face_parser = shared_lip_nets(key, _load)
            self.model = self.unet
            self.timesteps = torch.tensor([0], device=self.device)
            log_model(unet_bin, int(self.img_size), self.device)
            logger.info(
                f"Đã nạp MuseTalk ({'V1.5' if found['v15'] else 'V1.0'}, fp16={self.use_fp16}, "
                f"pad=[{self.audio_padding_left},{self.audio_padding_right}], batch={self.batch_size}, "
                f"mask={self.parsing_mode if self.face_parser else 'elip'}) trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.error(f"Lỗi nạp MuseTalk ({exc})")
            self.model = self.vae = self.unet = self.pe = self.whisper = None

    def prepared_signature(self) -> str:
        """Đổi tọa độ, lề cằm, kiểu mặt nạ hay số khung thì dữ liệu trong musetalk/ hết hiệu lực."""
        rolls = [round(self.roll_deg(i), 3) for i in range(len(self.frames))]
        raw = json.dumps([self.coords, self.extra_margin, self.parsing_mode, len(self.frames), rolls, self.closed_reference()], separators=(",", ":"))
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
            face_bgr = cv2.resize(self.upright_crop(frame, box, idx), (256, 256), interpolation=cv2.INTER_LANCZOS4)
            input_latent = self.vae.get_latents_for_unet(face_bgr).to(device=self.device, dtype=self.dtype)
            ref = self.closed_reference()
            if ref is not None and ref != idx:  # bốn kênh sau là ảnh tham chiếu: dùng khung khép môi để model không chép nụ cười hở răng
                if ref not in self._latent_cache:
                    img = self.frames[ref]
                    self._get_cached_latent(ref, img, self._get_musetalk_box(ref, img.shape[:2]))
                input_latent = torch.cat([input_latent[:, :4], self._latent_cache[ref][:, 4:]], dim=1)
            if len(self._latent_cache) < self._cache_limit or idx == ref:
                self._latent_cache[idx] = input_latent
        return input_latent

    def _with_reference(self, latent: torch.Tensor, closed: float = 0.0) -> torch.Tensor:
        """Latent dựng sẵn mang ảnh tham chiếu khép môi; lúc có tiếng đổi sang khung đang nói bình thường để miệng mở đủ biên độ."""
        ref = self.speech_reference()
        if ref is None or closed >= 1.0:
            return latent
        if self._speech_latent is None:
            img = self.frames[ref]
            face = cv2.resize(self.upright_crop(img, self._get_musetalk_box(ref, img.shape[:2]), ref), (256, 256), interpolation=cv2.INTER_LANCZOS4)
            self._speech_latent = self.vae.get_latents_for_unet(face).to(device=self.device, dtype=self.dtype)[:, 4:]
        return torch.cat([latent[:, :4], closed * latent[:, 4:] + (1.0 - closed) * self._speech_latent], dim=1)

    def _silent_feature(self) -> np.ndarray:
        """Đặc trưng Whisper [50, 384] của một đoạn im lặng, để đưa miệng về khép trong các khoảng nghỉ."""
        if self._quiet_feat is None:
            pads = [self.audio_padding_left, self.audio_padding_right]
            self._quiet_feat = self.whisper.get_sliced_feature(self.whisper.audio2feat(np.zeros(16000, np.float32)), 12, pads, 25)[0]
        return self._quiet_feat

    def _extract_whisper_chunk(self, audio_16k: np.ndarray) -> np.ndarray | None:
        """
        Trích xuất cửa sổ Whisper căn đúng TÂM t_target (200ms trong cửa sổ đối xứng 400ms)
        với audio_padding_length_left / audio_padding_length_right cấu hình trong config.yaml.
        """
        aud_feat = self.whisper.audio2feat(level_speech(audio_16k))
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

    def _predict(self, latents: torch.Tensor, audio: torch.Tensor, speech: torch.Tensor | None = None) -> np.ndarray:
        """Một lô latent [B, 8, 32, 32] + đặc trưng Whisper [B, 50, 384] -> ảnh BGR uint8 [B, 256, 256, 3]."""
        quiet = torch.from_numpy(self._silent_feature()).to(audio)[None]
        audio = quiet + AUDIO_GAIN * (audio - quiet)  # nhấn phần khác với im lặng để nguyên âm mở rõ hơn
        pred = self.unet.model(latents, self.timesteps, encoder_hidden_states=self.pe(audio)).sample
        return self._drop_jaw(self.vae.decode_latents(pred), None if speech is None else speech.cpu().numpy())

    def _drop_jaw(self, faces: np.ndarray, speech: np.ndarray | None = None) -> np.ndarray:
        """
        MuseTalk nói tiếng Việt hay mở miệng nhỏ hơn người thật. Khi khoang miệng đã hé, kéo giãn phần dưới khoang miệng xuống và
        hạ môi dưới, cằm theo; miệng đang khép thì giữ nguyên nên nhịp khép mở vẫn hoàn toàn do âm thanh quyết định.
        speech: 1 lúc có tiếng, 0 trong khoảng lặng.
        """
        if self.face_parser is None or OPEN_GAIN <= 1.0:
            return faces
        size = faces.shape[1]
        x = torch.from_numpy(np.ascontiguousarray(faces[..., ::-1])).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        mean, std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        seg = self.face_parser.net((torch.nn.functional.interpolate(x, size=(512, 512), mode="bilinear") - mean) / std)[0]
        seg = torch.nn.functional.interpolate(seg.float(), size=(size, size), mode="bilinear").argmax(1).cpu().numpy()
        out = np.array(faces)
        ys = np.arange(size, dtype=np.float32)
        for k in range(len(out)):
            inner, lips = seg[k] == 11, np.isin(seg[k], (11, 12, 13))
            cols, lip_c, lip_r = np.flatnonzero(inner.any(0)), np.flatnonzero(lips.any(0)), np.flatnonzero(lips.any(1))
            if cols.size < 6 or lip_c.size < 20:
                continue
            heights = inner[:, cols].sum(0)
            core = cols[heights >= np.percentile(heights, 60)]
            gap = float(heights.max())
            drop = min((OPEN_GAIN - 1.0) * gap, 0.055 * size) * float(np.clip((gap - 2.0) / 3.0, 0.0, 1.0)) * (1.0 if speech is None else float(speech[k]))
            if drop < 0.5:
                continue
            top = float(np.median(inner[:, core].argmax(0)))
            low, chin = top + gap, float(size - 1)
            lip_low = max(low + 4.0, float(lip_r[-1]))
            center, half = 0.5 * (lip_c[0] + lip_c[-1]), 0.5 * (lip_c[-1] - lip_c[0])
            start = top + 0.3 * gap  # răng trên giữ nguyên, chỉ giãn phần dưới
            weight = np.cos(np.clip(np.abs(ys - center) / (1.55 * half), 0.0, 1.0) * np.pi / 2.0) ** 2
            shift = np.interp(ys, (start, low, lip_low, 0.5 * (lip_low + chin), chin), (0.0, 1.0, 1.0, 0.55, 0.0)) * drop
            map_y = np.stack([np.interp(ys, ys + w * shift, ys) for w in weight], axis=1).astype(np.float32)
            out[k] = cv2.remap(out[k], np.tile(ys, (size, 1)), map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return out

    def _paste(self, frame: np.ndarray, pred: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Dán vùng miệng theo mặt nạ hàm của BiSeNet, rồi làm nét bằng đúng bước dùng chung với Wav2Lip."""
        y1, y2, x1, x2 = box
        return self._blend_lower_face(
            frame,
            self.tilt_back(pred, box, idx),
            box,
            frame_idx=idx,
            custom_mask=self._get_face_parsing_mask(idx, frame[y1:y2, x1:x2]) if self._geo is None else None,
            mouth_center_y_ratio=0.76,
            mouth_rx_ratio=0.28,
            mouth_ry_ratio=0.16,
            top_cut_ratio=0.53,
            feather_ratio=0.065,
            unsharp_strength=self.unsharp_strength,
            suppress_magenta=False,
            enhance_roll=self.roll_deg(idx),
        )

    @torch.inference_mode()
    def render_muxed_frames(
        self,
        pcm_48k: np.ndarray,
        n_frames: int,
        fps: int = 25,
        offset_frames: int = 0,
        batch_size: int = 4,
        debug_capture: list | None = None,
        should_stop=None,
        sample_rate: int = 48000,
    ) -> tuple[list[np.ndarray], int]:
        """
        Dựng cả câu một lượt: Whisper chạy đúng 1 lần trên toàn bộ âm thanh (16kHz mono float32), rồi UNet + VAE theo lô.
        Khung i lấy đặc trưng quanh thời điểm (i + offset_frames) / fps.
        """
        if self.unet is None:
            return [], 0
        raw = np.asarray(pcm_48k).reshape(-1)
        if raw.size == 0 or n_frames <= 0:
            return [], 0
        feats = self.whisper.audio2feat(level_speech(to_float16k(raw, sample_rate)))
        quiet = self._silent_feature()
        closed = self.silence_weights(raw, sample_rate, int(n_frames) + abs(int(offset_frames)), fps)
        n_steps = int(np.ceil(raw.size / float(sample_rate) * 50.0))
        pads = [self.audio_padding_left, self.audio_padding_right]
        bs = max(1, int(batch_size))
        out_frames: list[np.ndarray] = []
        lip_diffs: list[float] = []
        prev_lip = None
        infer_s = blend_s = 0.0
        for start in range(0, int(n_frames), bs):
            if should_stop is not None and should_stop():
                raise TimeoutError("Quá thời gian cho phép khi suy luận khẩu hình.")
            t_inf = time.perf_counter()
            meta, latents, chunks, speech = [], [], [], []
            for f_i in range(start, min(start + bs, int(n_frames))):
                idx, frame = self.next_base_frame()
                box = self._get_musetalk_box(idx, frame.shape[:2])
                c = float(closed[max(0, f_i + int(offset_frames))])
                latents.append(self._with_reference(self._get_cached_latent(idx, frame, box), c))
                chunks.append((1.0 - c) * self.whisper.get_sliced_feature(feats, f_i + int(offset_frames), pads, fps)[0] + c * quiet)
                speech.append(1.0 - c)
                meta.append((f_i, idx, frame, box))
            aud = torch.from_numpy(np.stack(chunks).astype(np.float32)).to(self.device, self.dtype)
            preds = run_split_on_oom(self._predict, torch.cat(latents), aud, torch.tensor(speech))
            t_blend = time.perf_counter()
            infer_s += t_blend - t_inf
            for (f_i, idx, frame, box), pred in zip(meta, preds):
                pred = np.ascontiguousarray(pred)
                lip = cv2.cvtColor(pred[148:225, 72:184], cv2.COLOR_BGR2GRAY)
                if prev_lip is not None:
                    lip_diffs.append(float(cv2.absdiff(lip, prev_lip).max()))
                prev_lip = lip
                y1, y2, x1, x2 = box
                orig = frame[y1:y2, x1:x2].copy() if debug_capture is not None else None
                blended = self._paste(frame, pred, box, idx)
                if debug_capture is not None:
                    debug_capture.append((f_i, idx, box, orig, pred.copy(), blended[y1:y2, x1:x2].copy()))
                out_frames.append(blended)
            blend_s += time.perf_counter() - t_blend
        self.last_timing = {"inference_s": infer_s, "blend_s": blend_s}
        self.last_lip_diffs = lip_diffs
        return out_frames, min(n_steps, len(feats))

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
                self.update_audio_48k(w)
                box = self._get_musetalk_box(idx, frame.shape[:2])
                aud_chunk = self._extract_whisper_chunk(self.audio_16k)
                if aud_chunk is None:
                    meta_list.append((idx, frame, box, False))
                    continue
                latents_list.append(self._with_reference(self._get_cached_latent(idx, frame, box)))
                aud_list.append(aud_chunk)
                meta_list.append((idx, frame, box, True))

            recon_list = []
            if latents_list:
                lat_b = torch.cat(latents_list, dim=0)
                aud_b = torch.from_numpy(np.stack(aud_list, axis=0)).to(device=self.device, dtype=self.dtype)
                recon_list = list(run_split_on_oom(self._predict, lat_b, aud_b))

            r_ptr = 0
            for idx, frame, box, ran in meta_list:
                if not ran:
                    results.append(frame)
                    continue
                pred_bgr = np.ascontiguousarray(recon_list[r_ptr], dtype=np.uint8)
                r_ptr += 1
                results.append(self._paste(frame, pred_bgr, box, idx))
        return results

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        self.update_audio_48k(audio_chunk)

        if self.unet is None or self.vae is None or self.whisper is None:
            return frame

        if audio_chunk is None:  # không trong lượt nói
            self._prev_pred = None
            return frame

        try:
            box = self._get_musetalk_box(idx, frame.shape[:2])
            input_latent = self._with_reference(self._get_cached_latent(idx, frame, box))

            aud_chunk = self._extract_whisper_chunk(self.audio_16k)
            if aud_chunk is None:
                return frame
            aud_t = torch.from_numpy(aud_chunk).unsqueeze(0).to(device=self.device, dtype=self.dtype)
            pred_bgr = np.ascontiguousarray(self._predict(input_latent, aud_t)[0])

            if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred_bgr.shape:
                pred_bgr = cv2.addWeighted(pred_bgr, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
            self._prev_pred = pred_bgr.copy()

            return self._paste(frame, pred_bgr, box, idx)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận MuseTalk, giữ khung gốc: {exc}")
            return frame
