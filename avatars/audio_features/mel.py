from typing import List

import numpy as np

from avatars.wav2lip import audio as w2l_audio
from .base_asr import BaseASR


class LipASR(BaseASR):
    def __init__(self, fps: int = 25, sample_rate: int = 16000, batch_size: int = 16):
        super().__init__(fps=fps, sample_rate=sample_rate, batch_size=batch_size)
        self.stride_left_size = 10
        self.stride_right_size = 10
        self.mel_idx_multiplier = 80.0 / float(self.fps)
        self.mel_step_size = 16

    def run_step(self) -> None:
        for _ in range(self.batch_size * 2):
            frame, frame_type, eventpoint = self.get_audio_frame()
            self.frames.append(frame)
            self.output_queue.put((frame, frame_type, eventpoint))

        if len(self.frames) <= self.stride_left_size + self.stride_right_size:
            return

        inputs = np.concatenate(self.frames, axis=0)
        mel = w2l_audio.melspectrogram(inputs)
        if np.isnan(mel).any():
            mel = np.nan_to_num(mel)

        left = int(self.stride_left_size / 2)
        num_frames = int((len(self.frames) - self.stride_left_size - self.stride_right_size) / 2)

        mel_chunks: List[np.ndarray] = []
        for i in range(num_frames):
            start_idx = int((i + left) * self.mel_idx_multiplier)
            if start_idx + self.mel_step_size > mel.shape[1]:
                chunk = mel[:, -self.mel_step_size:]
            else:
                chunk = mel[:, start_idx:start_idx + self.mel_step_size]
            if chunk.shape[1] < self.mel_step_size:
                chunk = np.pad(chunk, ((0, 0), (0, self.mel_step_size - chunk.shape[1])), mode="constant")
            mel_chunks.append(chunk)

        if mel_chunks:
            self.feat_queue.put(mel_chunks)

        keep = self.stride_left_size + self.stride_right_size
        self.frames = self.frames[-keep:]
