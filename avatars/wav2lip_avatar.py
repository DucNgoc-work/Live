import json
import os
import cv2
import numpy as np
from registry import AVATAR_REGISTRY
from avatars.base_avatar import BaseAvatar
from avatars.audio_features.mel import MelAudioFeature
from utils.logger import get_logger

logger = get_logger("Wav2LipAvatar")

@AVATAR_REGISTRY.register("wav2lip")
class Wav2LipAvatar(BaseAvatar):
    def __init__(self, avatar_id: str, video_path: str, checkpoint_path: str = "models/wav2lip.pth"):
        super().__init__(avatar_id=avatar_id, video_path=video_path)
        self.audio_feature = MelAudioFeature()
        self.checkpoint_path = checkpoint_path
        self.coords = self._load_coords()
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._last_box = None

        if os.path.exists(checkpoint_path):
            logger.info(f"Phát hiện model Wav2Lip tại {checkpoint_path} (device={self.device})")
        else:
            logger.info("Chưa có models/wav2lip.pth -> chạy chế độ đồng bộ khẩu hình nhẹ trên CPU.")

    def _load_coords(self) -> list:
        coords_path = os.path.join(self.avatar_dir, "coords.json")
        if os.path.exists(coords_path):
            with open(coords_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _get_face_box(self, idx: int, frame: np.ndarray):
        if idx < len(self.coords) and self.coords[idx] is not None:
            return self.coords[idx]
        if idx % 10 == 0 or self._last_box is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                self._last_box = [int(x), int(y), int(w), int(h)]
        return self._last_box

    def render_frame(self, audio_chunk: np.ndarray) -> np.ndarray:
        idx, frame = self.next_base_frame()
        self.audio_feature.push_audio(audio_chunk)
        level = self.audio_feature.get_energy()

        if level > 0.05:
            box = self._get_face_box(idx, frame)
            if box is not None:
                x, y, w, h = box
                my1 = max(0, int(y + h * 0.68))
                my2 = min(frame.shape[0], int(y + h * 0.90))
                mx1 = max(0, int(x + w * 0.25))
                mx2 = min(frame.shape[1], int(x + w * 0.75))
                shift = int(level * 4)
                if shift > 0 and my2 + shift < frame.shape[0] and mx2 > mx1:
                    roi = frame[my1:my2, mx1:mx2]
                    frame[my1 : my2 + shift, mx1:mx2] = cv2.resize(
                        roi, (mx2 - mx1, (my2 - my1) + shift)
                    )
            bar_w = int(level * 120)
            cv2.rectangle(
                frame,
                (16, frame.shape[0] - 28),
                (16 + bar_w, frame.shape[0] - 14),
                (37, 99, 235),
                -1,
            )
        return frame
