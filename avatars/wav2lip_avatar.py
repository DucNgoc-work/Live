import json
import os
import threading
import time
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from avatars.wav2lip import audio as w2l_audio
from avatars.wav2lip.models.wav2lip import Wav2Lip
from avatars.wav2lip.mouth_masks import wav2lip_box
from config import CONFIG, get_audio_lip_offset_frames
from registry import AVATAR_REGISTRY
from utils.audio import to_float16k
from utils.logger import get_logger

logger = get_logger("Wav2LipAvatar")

# Khi huấn luyện, Wav2Lip ghép khung f với cửa sổ mel bắt đầu từ khung f-1 (hàm get_segmented_mels),
# còn inference.py gốc lấy từ khung f nên miệng luôn sớm hơn tiếng 1 khung (40ms). Bù lại tại đây;
# AUDIO_LIP_OFFSET_FRAMES của người dùng (mặc định 0) được cộng thêm vào.
# Bù đủ 1 khung thì môi lại chậm: so với chuyển động miệng thật trong video gốc của 5 nhân vật, bản -1 chậm
# trung bình khoảng nửa khung, nên dùng -0.5 (mel 80 bước/giây nên dịch được dưới 1 khung).
MEL_ALIGN_FRAMES = -0.5
# Mọi nhân vật dùng chung một bản trọng số trong RAM (trước đây mỗi người nạp riêng ~145 MB)
_SHARED_MODELS: dict[tuple, torch.nn.Module] = {}
_SHARED_LOCK = threading.Lock()
# Mặt nạ dán không bao giờ lên quá nửa trên hộp mặt, nên 2 tầng giải mã cuối chỉ cần tính phần dưới.
DECODER_CROPS = {5: 7, 6: 19}  # tầng: số hàng bỏ ở đầu vào (24 và 48 hàng)
# Giá trị mel của im lặng khi symmetric_mels=True, max_abs_value=4.0. Đệm bằng 0 sẽ bị hiểu là có tiếng nói.
MEL_SILENCE = -float(w2l_audio.hp.max_abs_value)


@AVATAR_REGISTRY.register("wav2lip")
class Wav2LipAvatar(BaseAvatar):
    def __init__(self, avatar_id: str = "chinh", video_path: str | None = None, fps: int = 25, img_size: int = 96, model_name: str = "wav2lip"):
        super().__init__(avatar_id=avatar_id, video_path=video_path, model_name="wav2lip", fps=fps, img_size=96)
        w2l_cfg = (CONFIG.get("avatar", {}) or {}).get("wav2lip", {}) or {}
        self.pads = tuple(self.profile["pads"])
        self.mel_step_size = max(8, int(w2l_cfg.get("mel_step_size", 16)))
        self.prefer_gan = bool(w2l_cfg.get("prefer_gan", False))
        self.unsharp_strength = float(self.profile["sharpen_amount"])
        self.detail_unsharp = float(w2l_cfg.get("detail_unsharp", 0.0))
        self.upright_face = bool(w2l_cfg.get("upright_face", True))
        self.temporal_smooth = max(0.0, min(0.35, float(w2l_cfg.get("temporal_smooth", 0.0))))
        self._in_muxed_sentence: bool = False
        self.ref_frames: list[int] = []  # Khung tham chiếu cho từng khung nền, từ ref_frames.json
        ref_path = os.path.join(self.avatar_dir, "ref_frames.json")
        if os.path.isfile(ref_path):
            try:
                with open(ref_path, "r", encoding="utf-8") as f:
                    refs = json.load(f)["ref"]
                if len(refs) == len(self.frames) and all(0 <= int(r) < len(refs) for r in refs):
                    self.ref_frames = [int(r) for r in refs]
            except Exception as exc:
                logger.warning(f"Không đọc được {ref_path}: {exc}")
        self._sentence_fades: bool = False
        self._ref_faces: dict[int, np.ndarray] = {}
        self.last_timing: dict[str, float] = {}
        self.last_lip_diffs: list[float] = []

        self.checkpoint_path = self._resolve_checkpoint_path()
        self.model = None
        self._prev_pred: np.ndarray | None = None
        self.load_model()

    def _resolve_checkpoint_path(self) -> str:
        """
        Chọn trọng số cho slot Wav2Lip (ưu tiên active_weight cấu hình -> wav2lip256.pth -> wav2lip_gan.pth -> wav2lip.pth).
        """
        w2l_cfg = (CONFIG.get("avatar", {}) or {}).get("wav2lip", {}) or {}
        active_w = str(w2l_cfg.get("active_weight") or "").strip()
        if active_w:
            for base_dir in ("models", os.path.join("models", "wav2lip")):
                custom_p = os.path.join(base_dir, active_w)
                if os.path.isfile(custom_p):
                    return custom_p
        search_order = [
            os.path.join("models", "wav2lip256.pth"),
            os.path.join("models", "wav2lip", "wav2lip256.pth"),
            os.path.join("models", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip", "wav2lip_gan.pth"),
            os.path.join("models", "wav2lip.pth"),
            os.path.join("models", "wav2lip", "wav2lip.pth"),
        ]
        for p in search_order:
            if os.path.isfile(p):
                return p
        return os.path.join("models", "wav2lip.pth")

    def load_model(self):
        if not os.path.exists(self.checkpoint_path):
            logger.warning(f"Chưa có {self.checkpoint_path} -> không thể nạp {self.model_name}.")
            self.model = None
            return
        try:
            st = os.stat(self.checkpoint_path)
            key = (os.path.abspath(self.checkpoint_path), st.st_mtime_ns, st.st_size, str(self.device))
            with _SHARED_LOCK:
                model = _SHARED_MODELS.get(key)
                if model is None:
                    ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                    clean_state = {k.replace("module.", ""): v for k, v in state.items()}
                    model = Wav2Lip()
                    model.load_state_dict(clean_state, strict=True)
                    for p_name, p_val in model.named_parameters():
                        if p_val.is_floating_point() and not bool(torch.isfinite(p_val).all()):
                            raise ValueError(f"Tham số '{p_name}' chứa NaN/Inf.")
                    model = model.to(self.device).eval()
                    _SHARED_MODELS.clear()  # chỉ giữ bản trọng số mới nhất
                    _SHARED_MODELS[key] = model
            self.model = model
            bn = os.path.basename(self.checkpoint_path).lower()
            is_hd = "256" in bn
            is_gan = "gan" in bn
            variant = "256x256 HD" if is_hd else ("96x96 GAN" if is_gan else "96x96 Standard")
            if is_hd:
                self.img_size = 256
            if not is_gan and not is_hd and self.model_name == "wav2lip":
                logger.info(
                    "Đang dùng models/wav2lip.pth (96x96 Standard). Đặt thêm models/wav2lip_gan.pth để tăng độ nét răng/môi."
                )
            logger.info(
                f"Đã nạp Wav2Lip strict=True ({variant}, pads={self.pads}, mel_step={self.mel_step_size}, unsharp={self.unsharp_strength:.2f}) "
                f"từ {self.checkpoint_path} trên {self.device.upper()}"
            )
        except Exception as exc:
            logger.error(f"Lỗi nạp Wav2Lip strict=True ({self.checkpoint_path}): {exc}")
            self.model = None

    def _get_wav2lip_box(self, idx: int, frame_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """
        Hộp mặt (y1, y2, x1, x2) = coords_wav2lip.json + pads. Tọa độ đã được làm mượt EMA hai chiều khi dựng
        (genavatar.py), không EMA lại lúc chạy để hộp luôn khớp đúng khung và khớp mặt nạ môi.
        """
        H, W = frame_shape
        if idx < len(self.coords) and len(self.coords[idx]) == 4 and self.coords[idx][2] > 24 and self.coords[idx][3] > 24:
            return wav2lip_box(self.coords[idx], H, W, self.pads)
        return self.get_face_yxyx(idx, frame_shape, add_default_bottom_pad=False)

    def _roll_deg(self, idx: int) -> float:
        roll = self.face_rolls[idx] if self.upright_face and 0 <= idx < len(self.face_rolls) else 0.0
        return roll if abs(roll) >= 1.0 else 0.0

    def _ref_face(self, idx: int) -> np.ndarray | None:
        """
        Khuôn mặt tham chiếu (3 kênh sau của đầu vào). Khi huấn luyện Wav2Lip luôn lấy khung khác làm tham chiếu;
        đưa chính khung đang vẽ vào thì miệng gốc lẫn sang khẩu hình mới, làm m/b/p khép không kín.
        """
        ref = self.ref_frames[idx] if 0 <= idx < len(self.ref_frames) else idx
        if ref == idx:
            return None
        face = self._ref_faces.get(ref)
        if face is None:
            img = self.frames[ref]
            face = self._crop_face(img, self._get_wav2lip_box(ref, img.shape[:2]), ref)
            self._ref_faces[ref] = face
        return face

    def _face_input(self, frame: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Nửa trên khuôn mặt cần vẽ + khuôn mặt tham chiếu -> tensor [6, sz, sz] BGR trong dải [0, 1]."""
        sz = int(self.img_size)
        face = self._crop_face(frame, box, idx)
        ref = self._ref_face(idx)
        masked = face.copy()
        masked[sz // 2 :, :] = 0
        stacked = np.concatenate((masked, face if ref is None else ref), axis=2)
        return np.transpose(stacked.astype(np.float32) / 255.0, (2, 0, 1))

    def _infer(self, mel_t: torch.Tensor, img_t: torch.Tensor) -> np.ndarray:
        """Như Wav2Lip.forward nhưng bỏ tính phần trên khuôn mặt ở 2 tầng cuối (kết quả vùng miệng y hệt)."""
        m = self.model
        if int(self.img_size) != 96 or len(m.face_decoder_blocks) != 7:
            return m(mel_t, img_t).detach().cpu().numpy()
        feats = []
        x = img_t
        for block in m.face_encoder_blocks:
            x = block(x)
            feats.append(x)
        x = m.audio_encoder(mel_t)
        top = 0  # số hàng đã bỏ, tính ở độ phân giải hiện tại
        for i, block in enumerate(m.face_decoder_blocks):
            want = DECODER_CROPS.get(i, top)
            x = x[:, :, want - top :]
            x = block(x)
            top = want * 2 if i >= 2 else 0
            x = torch.cat((x, feats.pop()[:, :, top:]), dim=1)
        low = m.output_block(x).detach().cpu().numpy()
        out = img_t[:, 3:6].detach().cpu().numpy().copy()  # phần không tính: để ảnh tham chiếu, nằm ngoài mặt nạ
        out[:, :, top:] = low
        return out

    def _crop_face(self, frame: np.ndarray, box: tuple[int, int, int, int], idx: int) -> np.ndarray:
        """Cắt mặt về sz x sz, xoay thẳng nếu đầu nghiêng."""
        sz = int(self.img_size)
        y1, y2, x1, x2 = box
        roll = self._roll_deg(idx)
        if roll:
            fw, fh = x2 - x1, y2 - y1
            m = cv2.getRotationMatrix2D(((x1 + x2) * 0.5, (y1 + y2) * 0.5), roll, 1.0)
            m[0, 2] -= x1
            m[1, 2] -= y1
            crop = cv2.warpAffine(frame, m, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            crop = frame[y1:y2, x1:x2]
        return cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_AREA)

    def _paste(self, frame: np.ndarray, pred: np.ndarray, box: tuple[int, int, int, int], idx: int, scale: float = 1.0) -> np.ndarray:
        """Phóng to (và xoay trả lại góc nghiêng) rồi dán vùng miệng. Dùng chung cho mọi đường chạy."""
        roll = self._roll_deg(idx)
        face = pred
        if roll:
            y1, y2, x1, x2 = box
            fw, fh = x2 - x1, y2 - y1
            face = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
            m = cv2.getRotationMatrix2D((fw * 0.5, fh * 0.5), -roll, 1.0)
            face = cv2.warpAffine(face, m, (fw, fh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pf = self.profile
        return self._blend_lower_face(
            frame,
            face,
            box,
            frame_idx=idx,
            mouth_center_y_ratio=pf["mouth_cy_ratio"],
            mouth_rx_ratio=pf["mouth_rx_ratio"],
            mouth_ry_ratio=pf["mouth_ry_ratio"],
            top_cut_ratio=0.55,
            bottom_cut_ratio=pf["bottom_fade_end"],
            bottom_fade=(pf["bottom_fade_start"], pf["bottom_fade_end"]),
            feather_ratio=0.055,
            unsharp_strength=self.unsharp_strength,
            detail_unsharp=self.detail_unsharp,
            suppress_magenta=True,
            blend_scale=scale,
        )

    def _mel_window(self, mel: np.ndarray, start: int) -> np.ndarray:
        """Cửa sổ mel 16 bước, phần nằm ngoài clip được đệm bằng giá trị im lặng."""
        ms = int(self.mel_step_size)
        out = np.full((mel.shape[0], ms), MEL_SILENCE, dtype=np.float32)
        lo, hi = max(0, start), min(mel.shape[1], start + ms)
        if hi > lo:
            out[:, lo - start : hi - start] = mel[:, lo:hi]
        return out

    def _extract_center_mel(self, audio_16k: np.ndarray) -> np.ndarray:
        """
        Cửa sổ mel cho luồng trực tiếp: audio_16k dài 400ms, khung hình nằm ở chính giữa.
        Mel 80 bước/giây nên 1 khung 25fps = 3.2 bước.
        """
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1e-3:
            wav = wav * (0.90 / peak)
        mel = w2l_audio.melspectrogram(np.clip(wav, -1.0, 1.0))
        half_frame = 1.6
        center = wav.size / float(w2l_audio.hp.hop_size) / 2.0
        shift = (MEL_ALIGN_FRAMES + get_audio_lip_offset_frames(self.avatar_id)) * 3.2
        return self._mel_window(mel, int(round(center - half_frame + shift)))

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
        Render toàn bộ clip đồng bộ chuẩn Wav2Lip trên CPU (nhanh, KHÔNG trôi nhịp ở câu dài):
        - Resample PCM (sample_rate) -> 16kHz mono float32 [-1.0, 1.0] và peak normalize về ~0.90.
        - Tính Mel-spectrogram TOÀN BỘ clip 1 lần: [80, T_mel].
        - Khung i lấy cửa sổ mel bắt đầu tại int((i + offset_frames + MEL_ALIGN_FRAMES) * 80.0 / fps).
        - should_stop(): gọi trước mỗi lô, trả True thì dừng ngay (dùng cho giới hạn thời gian).
        - Trả về (out_frames, mel_frames).
        """
        if self.model is None:
            return [], 0
        raw = np.asarray(pcm_48k).reshape(-1)
        if raw.size == 0 or n_frames <= 0:
            return [], 0
        pcm_16k = to_float16k(raw, sample_rate)
        if pcm_16k.size < 640:
            pcm_16k = np.pad(pcm_16k, (0, 640 - pcm_16k.size))

        peak_16k = float(np.max(np.abs(pcm_16k))) if pcm_16k.size else 0.0
        if peak_16k > 1e-4:
            pcm_16k = pcm_16k * (0.90 / peak_16k)
        pcm_16k = np.clip(pcm_16k, -1.0, 1.0)

        mel = w2l_audio.melspectrogram(pcm_16k)
        mel_total = int(mel.shape[1])
        mel_idx_multiplier = 80.0 / float(max(1, fps))
        bs = max(1, int(batch_size or 4))
        out_frames: list[np.ndarray] = []
        infer_s = blend_s = 0.0
        lip_diffs: list[float] = []
        prev_lip = None

        for start_f in range(0, int(n_frames), bs):
            if should_stop is not None and should_stop():
                raise TimeoutError("Quá thời gian cho phép khi suy luận khẩu hình.")
            cnt = min(bs, int(n_frames) - start_f)
            t_prep = time.perf_counter()
            img_batch = []
            mel_batch = []
            meta = []
            for j in range(cnt):
                f_i = start_f + j
                idx, frame = self.next_base_frame()
                box = self._get_wav2lip_box(idx, frame.shape[:2])
                img_batch.append(self._face_input(frame, box, idx))
                mel_start = int(np.floor((f_i + int(offset_frames) + MEL_ALIGN_FRAMES) * mel_idx_multiplier))
                chunk = self._mel_window(mel, mel_start)
                mel_batch.append(chunk[None, :, :])
                meta.append((f_i, idx, frame, box))

            img_t = torch.from_numpy(np.stack(img_batch, axis=0)).to(self.device)
            mel_t = torch.from_numpy(np.stack(mel_batch, axis=0)).to(self.device)
            t_inf = time.perf_counter()
            blend_s += t_inf - t_prep  # cắt mặt + giải nén khung gốc tính chung vào phần xử lý ảnh
            preds = self._infer(mel_t, img_t)
            t_blend = time.perf_counter()
            infer_s += t_blend - t_inf

            for j, (f_i, idx, frame, box) in enumerate(meta):
                pred = np.clip(np.transpose(preds[j], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred
                orig_roi_dbg = None
                if debug_capture is not None:
                    y1, y2, x1, x2 = box
                    orig_roi_dbg = frame[y1:y2, x1:x2].copy()
                # Độ đổi của riêng vùng môi trên khuôn mặt đã căn thẳng, không lẫn tay, áo hay đầu chuyển động
                q = int(self.img_size)
                lip = cv2.cvtColor(pred[int(q * 0.58) : int(q * 0.88), int(q * 0.28) : int(q * 0.72)], cv2.COLOR_BGR2GRAY)
                if prev_lip is not None:
                    lip_diffs.append(float(cv2.absdiff(lip, prev_lip).max()))
                prev_lip = lip
                # 60ms đầu và 100ms cuối là khoảng lặng: chuyển dần từ/về miệng gốc để khớp ảnh preview.jpg
                scale = min(1.0, (f_i + 1) / 2.0, (int(n_frames) - 1 - f_i) / 5.0) if self._sentence_fades else 1.0
                blended = self._paste(frame, pred, box, idx, scale)
                if debug_capture is not None and orig_roi_dbg is not None:
                    y1, y2, x1, x2 = box
                    debug_capture.append((f_i, idx, box, orig_roi_dbg, pred.copy(), blended[y1:y2, x1:x2].copy()))
                out_frames.append(blended)
            blend_s += time.perf_counter() - t_blend
        self.last_timing = {"inference_s": infer_s, "blend_s": blend_s}
        self.last_lip_diffs = lip_diffs
        return out_frames, mel_total

    @torch.inference_mode()
    def render_batch(self, audio_windows_48k: list[np.ndarray], force_lip: bool = False) -> list[np.ndarray]:
        """Suy luận gộp theo lô (batch_size=2 giúp giảm ~40% thời gian suy luận mỗi frame trên CPU)."""
        if not audio_windows_48k:
            return []
        if self.model is None or len(audio_windows_48k) == 1:
            return [self.get_frame(w, force_lip=force_lip) for w in audio_windows_48k]

        out_frames: list[np.ndarray | None] = [None] * len(audio_windows_48k)
        active_indices: list[int] = []
        active_meta = []
        img_batch = []
        mel_batch = []

        for i, w in enumerate(audio_windows_48k):
            idx, frame = self.next_base_frame()
            rms = self.update_audio_48k(w)
            speaking, alpha = self._step_speech_state(rms, force_lip)
            if alpha <= 0.01 and not getattr(self, "_in_muxed_sentence", False):
                self._prev_pred = None
                out_frames[i] = frame
                continue
            box = self._get_wav2lip_box(idx, frame.shape[:2])
            if not speaking and not getattr(self, "_in_muxed_sentence", False) and self._last_fade_pred is not None:
                out_frames[i] = self._paste(frame, self._last_fade_pred, box, idx, alpha)
                continue
            img_batch.append(self._face_input(frame, box, idx))
            mel_batch.append(self._extract_center_mel(self.audio_16k)[None, :, :])
            active_indices.append(i)
            active_meta.append((idx, frame, box, alpha))

        if active_meta:
            img_t = torch.from_numpy(np.stack(img_batch, axis=0)).to(self.device)
            mel_t = torch.from_numpy(np.stack(mel_batch, axis=0)).to(self.device)
            preds = self._infer(mel_t, img_t)

            for j, (idx, frame, box, alpha) in enumerate(active_meta):
                pred = np.clip(np.transpose(preds[j], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred
                out_frames[active_indices[j]] = self._paste(
                    frame, pred, box, idx, 1.0 if getattr(self, "_in_muxed_sentence", False) else alpha
                )
        return [f for f in out_frames if f is not None]

    @torch.inference_mode()
    def get_frame(self, audio_chunk: np.ndarray | None = None, force_lip: bool = False) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.model is None:
            return self._audio_reactive_mouth(frame, idx, rms)

        speaking, alpha = self._step_speech_state(rms, force_lip)
        if alpha <= 0.01 and not getattr(self, "_in_muxed_sentence", False):
            self._prev_pred = None
            return frame

        try:
            box = self._get_wav2lip_box(idx, frame.shape[:2])
            if not speaking and not getattr(self, "_in_muxed_sentence", False) and self._last_fade_pred is not None:
                pred = self._last_fade_pred
            else:
                mel_chunk = self._extract_center_mel(self.audio_16k)
                mel_t = torch.from_numpy(mel_chunk).unsqueeze(0).unsqueeze(0).to(self.device)
                img_t = torch.from_numpy(self._face_input(frame, box, idx)).unsqueeze(0).to(self.device)
                pred = self._infer(mel_t, img_t)[0]
                pred = np.clip(np.transpose(pred, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)

                if self.temporal_smooth > 0.0 and self._prev_pred is not None and self._prev_pred.shape == pred.shape:
                    pred = cv2.addWeighted(pred, 1.0 - self.temporal_smooth, self._prev_pred, self.temporal_smooth, 0)
                self._prev_pred = pred.copy()
                self._last_fade_pred = pred

            return self._paste(frame, pred, box, idx, 1.0 if getattr(self, "_in_muxed_sentence", False) else alpha)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận Wav2Lip -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
