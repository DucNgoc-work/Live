"""
Chẩn đoán trực tiếp khẩu hình & âm thanh cho avatar minhthu -> xuất thư mục debug_lip/:
  - debug_lip/test_raw.wav        : Audio sau khi viXTTS tổng hợp + VAD/energy trim + peak norm 0.90
  - debug_lip/test_sync.mp4       : Video đồng bộ FFmpeg CFR 25fps
  - debug_lip/mouth_compare.jpg   : Ảnh so sánh 3 cột (6 mốc âm môi m/b/p/o/u/a):
                                    Ảnh gốc | Đầu ra thô Wav2Lip | Sau khi dán mặt nạ
  - data/avatars/minhthu/idle_closed.mp4 : Vòng lặp nghỉ ngậm miệng mượt mà (ping-pong 25fps CFR)
"""
import json
import os
import shutil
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

from avatars.wav2lip import audio as w2l_audio
from avatars.wav2lip_avatar import Wav2LipAvatar
from config import get_audio_lip_offset_frames
from server.muxed_renderer import _resize_frame_keep_hd
from server.routes import _build_idle_closed_mp4_sync
from tts.local_vixtts import ensure_loaded, synthesize_wav_bytes
from utils.audio import decode_bytes_to_pcm16

TEST_TEXT = "Nhịp sống hối hả dường như chậm lại đôi chút, mình bán bộ mỹ phẩm mới."
OUT_DIR = ROOT / "debug_lip"
OUT_WAV = OUT_DIR / "test_raw.wav"
OUT_MP4 = OUT_DIR / "test_sync.mp4"
OUT_CMP = OUT_DIR / "mouth_compare.jpg"
REF_WAV = str((ROOT / "data" / "avatars" / "minhthu" / "ref_voice.wav").resolve())


def _measure_trailing_silence_s(wav_f32: np.ndarray, sr: int = 24000, thresh: float = 0.018) -> tuple[float, float, float]:
    win = max(1, int(sr * 0.015))
    nw = wav_f32.size // win
    if nw < 2:
        return 0.0, 0.0, 0.0
    rms = np.sqrt(np.mean(wav_f32[: nw * win].reshape(nw, win) ** 2, axis=1))
    act = np.flatnonzero(rms >= thresh)
    if act.size == 0:
        dur = wav_f32.size / float(sr)
        return dur, dur, dur
    lead_s = int(act[0]) * 0.015
    trail_s = (nw - 1 - int(act[-1])) * 0.015
    # longest internal silence gap
    max_gap = 0.0
    cur = 0
    for k in range(int(act[0]), int(act[-1]) + 1):
        if rms[k] < thresh:
            cur += 1
            if cur * 0.015 > max_gap:
                max_gap = cur * 0.015
        else:
            cur = 0
    return lead_s, trail_s, max_gap


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[DIAG] avatar=minhthu | text={TEST_TEXT!r}")
    assert ensure_loaded("models/vixtts", REF_WAV), "Không nạp được viXTTS!"

    # 1) Synthesize WAV (logs [TTS_CHECK] with raw_wav_s & trimmed_wav_s)
    t_tts = time.perf_counter()
    wav_bytes = synthesize_wav_bytes(TEST_TEXT, REF_WAV, language="vi")
    dt_tts = time.perf_counter() - t_tts
    OUT_WAV.write_bytes(wav_bytes)

    with wave.open(str(OUT_WAV), "rb") as wf:
        sr, ch, nf = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(nf)
    wav_f32 = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    trimmed_wav_s = nf / float(sr)
    audio_rms = float(np.sqrt(np.mean(wav_f32 ** 2)))
    lead_s, trail_s, max_gap_s = _measure_trailing_silence_s(wav_f32, sr=sr)
    print(f"[DIAG] test_raw.wav: sr={sr}Hz ch={ch} dur={trimmed_wav_s:.3f}s rms={audio_rms:.4f} lead_sil={lead_s:.3f}s trail_sil={trail_s:.3f}s max_internal_gap={max_gap_s:.3f}s tts_time={dt_tts:.2f}s")

    # 2) Render Wav2Lip frames with debug_capture
    pcm_48k = decode_bytes_to_pcm16(wav_bytes, target_rate=48000, trim_silence=False)
    fps = 25
    n_frames = max(1, int(round((pcm_48k.size / 48000.0) * fps)))
    offset_f = get_audio_lip_offset_frames()

    av = Wav2LipAvatar(avatar_id="minhthu", fps=fps)
    weight_file = os.path.basename(av.checkpoint_path)
    t_ren = time.perf_counter()
    dbg_capture = []
    frames, mel_frames = av.render_muxed_frames(
        pcm_48k,
        n_frames=n_frames,
        fps=fps,
        offset_frames=offset_f,
        batch_size=4,
        debug_capture=dbg_capture,
    )
    assert frames, "Wav2Lip không trả về frame nào!"

    # 3) Mux with FFmpeg CFR 25fps (-af "aresample=async=1:first_pts=0" -shortest)
    ffmpeg_bin = shutil.which("ffmpeg")
    first_scaled, out_w, out_h = _resize_frame_keep_hd(frames[0], 960)
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(OUT_WAV),
        "-r", str(fps), "-fps_mode", "cfr",
        "-af", "aresample=async=1:first_pts=0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "24000", "-ac", "1",
        "-movflags", "+faststart", "-shortest", str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for fr in frames:
        sc, _, _ = _resize_frame_keep_hd(fr, 960)
        proc.stdin.write(sc.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait(timeout=120)
    assert rc == 0, f"FFmpeg error ({rc}): {err}"
    dt_ren = time.perf_counter() - t_ren

    # 4) Build 6x3 mouth_compare.jpg at high-diff / labial timestamps
    raw_diffs = []
    blend_diffs = []
    for f_i, orig_r, raw_r, blend_r in dbg_capture:
        h = orig_r.shape[0]
        m_slice = slice(int(h * 0.56), int(h * 0.88))
        raw_diffs.append((f_i, float(np.mean(np.abs(raw_r[m_slice].astype(np.float32) - orig_r[m_slice].astype(np.float32))))))
        blend_diffs.append((f_i, float(np.mean(np.abs(blend_r[m_slice].astype(np.float32) - orig_r[m_slice].astype(np.float32))))))

    # Chọn 6 mốc trải đều trên câu nói
    n_cap = len(dbg_capture)
    pick_idxs = [int(round(k * (n_cap - 1) / 5.0)) for k in range(6)] if n_cap >= 6 else list(range(n_cap))
    cell_w, cell_h = 220, 260
    rows = []
    for pi in pick_idxs:
        f_i, orig_r, raw_r, blend_r = dbg_capture[pi]
        t_s = f_i / float(fps)
        c1 = cv2.resize(orig_r, (cell_w, cell_h), interpolation=cv2.INTER_LANCZOS4)
        c2 = cv2.resize(raw_r, (cell_w, cell_h), interpolation=cv2.INTER_LANCZOS4)
        c3 = cv2.resize(blend_r, (cell_w, cell_h), interpolation=cv2.INTER_LANCZOS4)
        cv2.putText(c1, f"Orig t={t_s:.2f}s (f{f_i})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(c2, f"Raw Wav2Lip d={raw_diffs[pi][1]:.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(c3, f"Blended d={blend_diffs[pi][1]:.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([c1, c2, c3]))
    cv2.imwrite(str(OUT_CMP), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # 5) Probe MP4
    pr = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
            "-of", "json", str(OUT_MP4),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    info = json.loads(pr.stdout)
    v_s = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    a_s = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    vid_frames = int(v_s.get("nb_frames") or 0)
    dur_mp4 = float((info.get("format") or {}).get("duration") or v_s.get("duration") or 0.0)
    delta_s = dur_mp4 - trimmed_wav_s

    avg_raw_d = float(np.mean([d for _, d in raw_diffs]))
    max_raw_d = float(np.max([d for _, d in raw_diffs]))
    avg_blend_d = float(np.mean([d for _, d in blend_diffs]))
    max_blend_d = float(np.max([d for _, d in blend_diffs]))
    print(
        f"\n[LIP_DIFF] raw_wav2lip: mean={avg_raw_d:.2f} max={max_raw_d:.2f} | "
        f"blended: mean={avg_blend_d:.2f} max={max_blend_d:.2f} | ratio={avg_blend_d / max(1e-6, avg_raw_d):.2f}"
    )

    # 6) Pre-generate idle_closed.mp4 for minhthu
    t_idle = time.perf_counter()
    idle_mp4 = _build_idle_closed_mp4_sync("minhthu")
    print(f"[IDLE] Generated {idle_mp4} ({os.path.getsize(idle_mp4) // 1024} KB) in {time.perf_counter()-t_idle:.2f}s")

    print("\n=== BẢNG LOG [SYNC] CHẨN ĐOÁN ===")
    print(
        f"trimmed_wav_s={trimmed_wav_s:.3f}s | mel_frames={mel_frames} | video_frames={vid_frames} | "
        f"duration_mp4={dur_mp4:.3f}s | delta_s={delta_s:+.4f}s | weight_file={weight_file} | "
        f"audio_lip_offset={offset_f:+d} | audio_rms={audio_rms:.4f} | render_time_s={dt_ren:.2f}s | "
        f"r_fps={v_s.get('r_frame_rate')} avg_fps={v_s.get('avg_frame_rate')} a_dur={a_s.get('duration')}"
    )
    print(f"FILES:\n  {OUT_WAV}\n  {OUT_MP4}\n  {OUT_CMP}\n  {idle_mp4}")
    print("DEBUG_LIP_DIAG_DONE")


if __name__ == "__main__":
    main()
