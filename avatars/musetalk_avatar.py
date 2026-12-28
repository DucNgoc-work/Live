import os
import cv2
import numpy as np
import torch
from avatars.base_avatar import BaseAvatar
from registry import AVATAR_REGISTRY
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
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.load_model()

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
        whisper_pt = os.path.join("models", "whisper", "whisper_tiny.pt")
        if not os.path.exists(whisper_pt):
            whisper_pt = os.path.join("models", "whisper", "tiny.pt")

        missing = [p for p in (unet_cfg, unet_bin, vae_dir, whisper_pt) if not os.path.exists(p)]
        if missing:
            logger.warning(f"MuseTalk thiếu trọng số: {missing} -> dùng chế độ đồng bộ miệng dự phòng.")
            return

        try:
            from avatars.musetalk.models.vae import VAE
            from avatars.musetalk.models.unet import UNet, PositionalEncoding
            from avatars.musetalk.whisper.audio2feature import Audio2Feature

            self.vae = VAE(model_path=vae_dir)
            self.unet = UNet(unet_config=unet_cfg, model_path=unet_bin, use_float16=(self.device == "cuda"))
            self.pe = PositionalEncoding(d_model=384).to(self.device)
            if self.device == "cuda":
                self.vae.vae = self.vae.vae.half().to(self.device)
                self.unet.model = self.unet.model.half().to(self.device)
                self.pe = self.pe.half()
            self.whisper = Audio2Feature(model_path=whisper_pt)
            self.timesteps = torch.tensor([0], device=self.device)
            logger.info(f"Đã nạp MuseTalk (fp16={self.device == 'cuda'}) thành công trên {self.device.upper()}")
        except Exception as exc:
            logger.error(f"Lỗi nạp MuseTalk ({exc}) -> dùng chế độ đồng bộ miệng dự phòng.")
            self.vae = self.unet = self.pe = self.whisper = None

    @torch.no_grad()
    def get_frame(self, audio_chunk: np.ndarray | None = None) -> np.ndarray:
        idx, frame = self.next_base_frame()
        rms = self.update_audio_48k(audio_chunk)

        if self.unet is None or self.vae is None or self.whisper is None:
            return self._audio_reactive_mouth(frame, idx, rms)
        if rms < 0.012:
            return frame

        try:
            box = self.get_face_yxyx(idx, frame.shape[:2])
            y1, y2, x1, x2 = box
            face_bgr = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA)
            input_latent = self.vae.get_latents_for_unet(face_bgr).to(device=self.device, dtype=self.dtype)

            aud_feat = self.whisper.audio2feat(self.audio_16k)
            aud_chunks = self.whisper.feature2chunks(feature_array=aud_feat, fps=self.fps)
            if not aud_chunks:
                return frame
            aud_t = torch.from_numpy(np.asarray(aud_chunks[-1], dtype=np.float32)).unsqueeze(0).to(device=self.device, dtype=self.dtype)
            aud_t = self.pe(aud_t)

            pred_latents = self.unet.model(input_latent, self.timesteps, encoder_hidden_states=aud_t).sample
            recon = self.vae.decode_latents(pred_latents)
            pred_bgr = recon[0] if isinstance(recon, (list, tuple, np.ndarray)) else recon
            return self._blend_lower_face(frame, pred_bgr, box)
        except Exception as exc:
            if not self._err_logged:
                self._err_logged = True
                logger.warning(f"Lỗi suy luận MuseTalk -> fallback: {exc}")
            return self._audio_reactive_mouth(frame, idx, rms)
