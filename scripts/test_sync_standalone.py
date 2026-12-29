"""
Kiểm tra độc lập pipeline viXTTS + Wav2Lip + FFmpeg CFR 25fps cho avatar minhthu.
Lưu ra test_vi.wav và test_sync.mp4 ngay tại thư mục dự án C:\\Users\\Le DucNgoc\\Desktop\\Live.
"""
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("COQUI_TOS_AGREED", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2
import numpy as np
import torch

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass
cv2.setNumThreads(1)

from avatars.wav2lip_avatar import Wav2LipAvatar
from server.muxed_renderer import render_muxed_mp4_sync
from tts.local_vixtts import ensure_loaded, synthesize_wav_bytes
from utils.audio import decode_bytes_to_pcm16

TEST_TEXT = "Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới."
REF_WAV = str((ROOT / "data" / "avatars" / "minhthu" / "ref_voice.wav").resolve())
OUT_WAV = ROOT / "test_vi.wav"
OUT_MP4 = ROOT / "test_sync.mp4"


def main():
    t_all = time.perf_counter()
    print(f"[SYNC] Standalone test: avatar=minhthu | text='{TEST_TEXT}'")
    print(f"[SYNC] ref_wav={REF_WAV}")

    assert ensure_loaded("models/vixtts", REF_WAV), "Không nạp được viXTTS!"
    t_tts = time.perf_counter()
    wav_bytes = synthesize_wav_bytes(TEST_TEXT, REF_WAV, language="vi")
    dt_tts = time.perf_counter() - t_tts
    OUT_WAV.write_bytes(wav_bytes)

    with wave.open(str(OUT_WAV), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    duration_wav = nf / float(sr)
    audio_rms = float(np.sqrt(np.mean(arr ** 2)))
    print(f"[SYNC] Saved {OUT_WAV.name} | sr={sr}Hz ch={ch} duration_wav={duration_wav:.3f}s audio_rms={audio_rms:.4f} tts_time={dt_tts:.2f}s")

    pcm_48k = decode_bytes_to_pcm16(wav_bytes, target_rate=48000, trim_silence=False)
    av = Wav2LipAvatar(avatar_id="minhthu", fps=25)
    t_ren = time.perf_counter()
    render_muxed_mp4_sync(av, pcm_48k, str(OUT_MP4), fps=25, batch_size=4, tail_idle_crossfade=True)
    dt_ren = time.perf_counter() - t_ren

    # Tính mel_frames chính xác theo WAV 16kHz (hop=200)
    from avatars.wav2lip import audio as w2l_audio
    pcm_16k = decode_bytes_to_pcm16(wav_bytes, target_rate=16000, trim_silence=False).astype(np.float32) / 32768.0
    mel = w2l_audio.melspectrogram(np.clip(pcm_16k, -1.0, 1.0))
    mel_frames = int(mel.shape[1])

    pr = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
            "-of", "json", str(OUT_MP4),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    info = json.loads(pr.stdout)
    v_s = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    a_s = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    video_frames = int(v_s.get("nb_frames") or 0)
    dur_v = float(v_s.get("duration") or 0.0)
    dur_a = float(a_s.get("duration") or 0.0)
    duration_mp4 = float((info.get("format") or {}).get("duration") or dur_v)
    expected_wav_plus_tail = duration_wav + 0.240  # 6 tail idle frames @ 25fps
    delta_s = duration_mp4 - expected_wav_plus_tail

    print("\n=== KẾT QUẢ TEST ĐỘC LẬP (minhthu) ===")
    print(f"{'duration_wav':>12s} | {'mel_frames':>10s} | {'video_frames':>12s} | {'duration_mp4':>12s} | {'delta_s':>9s} | {'audio_rms':>9s} | {'render_time_s':>13s}")
    print("-" * 94)
    print(f"{duration_wav:11.3f}s | {mel_frames:10d} | {video_frames:12d} | {duration_mp4:11.3f}s | {delta_s:+8.4f}s | {audio_rms:9.4f} | {dt_ren:12.2f}s")
    print(f"video_stream={v_s.get('codec_name')} {v_s.get('width')}x{v_s.get('height')} r={v_s.get('r_frame_rate')} avg={v_s.get('avg_frame_rate')} dur={dur_v:.3f}s | audio_dur={dur_a:.3f}s | total_time={time.perf_counter()-t_all:.2f}s")
    assert audio_rms > 0.001, "Audio im lặng!"
    assert abs(delta_s) <= 0.08, f"Độ lệch thời lượng quá lớn: {delta_s:.4f}s"
    print("STANDALONE_TEST_PASSED")


if __name__ == "__main__":
    main()
