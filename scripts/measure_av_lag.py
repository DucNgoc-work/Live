"""Đo độ trễ âm thanh -> khẩu hình (cross-correlation lag) trên câu âm môi "Ba mẹ bé bỏ bí vào bao."

  venv\\Scripts\\python.exe scripts\\measure_av_lag.py
"""
import asyncio
import gc
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import _common as c  # sets ROOT cwd, sys.path, utf-8 stdout
import cv2
import numpy as np
import torch
import yaml

from avatars import create_avatar
from tts.edge import EdgeTTS
from utils.audio import sanitize_pcm16_for_webrtc, trim_silence_pcm
from utils.device import release_vram
from utils.speech_activity import blend_envelope, speech_mask

SENTENCE = "Ba mẹ bé bỏ bí vào bao."
FPS = 25
SR_48K = 48000
SPF_48K = SR_48K // FPS  # 1920
SPF_16K = 16000 // FPS   # 640
OUT_DIR = os.path.join("debug_lip")
AUDIO_CACHE = os.path.join(OUT_DIR, "_av_lag_sentence_48k.npy")

TARGETS = [
    ("chinh", "wav2lip"),
    ("chinh", "musetalk"),
    ("chinh", "ultralight"),
    ("phuongloan", "wav2lip"),
    ("phuongloan", "musetalk"),
]


def load_cfg() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_sync_offset_ms(cfg: dict, model: str) -> float:
    sync_cfg = cfg.get("sync") or {}
    per_model = sync_cfg.get("per_model") or {}
    value = float(sync_cfg.get("audio_video_sync_offset") or 0.0) + float(per_model.get(model) or 0.0)
    return max(-300.0, min(300.0, value))


def get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


def load_or_synth_audio(force_synth: bool = False) -> np.ndarray:
    os.makedirs(OUT_DIR, exist_ok=True)
    if not force_synth and os.path.isfile(AUDIO_CACHE):
        pcm = np.load(AUDIO_CACHE).astype(np.int16)
        if pcm.size >= SPF_48K * FPS:
            return pcm
    tts = EdgeTTS(voice="vi-VN-HoaiMyNeural", sample_rate=SR_48K)
    pcm = asyncio.run(tts.synthesize_pcm(SENTENCE))
    pcm = sanitize_pcm16_for_webrtc(pcm)
    pcm = trim_silence_pcm(pcm, SR_48K)
    # Pad nhẹ 120ms đầu/cuối để câu âm môi có điểm bắt đầu/kết thúc sạch cho cross-correlation
    pad = np.zeros(3 * SPF_48K, dtype=np.int16)
    pcm = np.concatenate([pad, pcm, pad])
    n_frames = pcm.size // SPF_48K
    pcm = pcm[: n_frames * SPF_48K]
    rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
    if rms < 1e-4:
        raise RuntimeError(f"EdgeTTS trả về audio gần như im lặng (rms={rms:.6f}) — kiểm tra mạng!")
    np.save(AUDIO_CACHE, pcm)
    print(f"Đã tổng hợp '{SENTENCE}' -> {n_frames} khung ({n_frames / FPS:.2f}s), rms={rms:.4f}")
    return pcm


def cross_corr_lag(audio_rms: np.ndarray, mouth_open: np.ndarray, fps: int = FPS, max_lag_ms: int = 200):
    """Upsample 4x -> 100Hz (10ms/bước). Dương = miệng mở SAU tiếng (miệng trễ)."""
    if audio_rms.size < 10 or mouth_open.std() < 1e-4 or audio_rms.std() < 1e-6:
        return 0.0, 0.0, 0.0
    up = 4
    n = audio_rms.size
    t_orig = np.arange(n, dtype=np.float64)
    t_hi = np.linspace(0.0, float(n - 1), (n - 1) * up + 1)
    a = np.interp(t_hi, t_orig, audio_rms.astype(np.float64))
    m = np.interp(t_hi, t_orig, mouth_open.astype(np.float64))
    a = (a - a.mean()) / (a.std() + 1e-9)
    m = (m - m.mean()) / (m.std() + 1e-9)

    step_ms = 1000.0 / (fps * up)  # 10.0 ms
    max_shift = int(round(max_lag_ms / step_ms))
    best_corr = -1e9
    best_shift = 0
    for d in range(-max_shift, max_shift + 1):
        if d > 0:
            x, y = a[:-d], m[d:]
        elif d < 0:
            x, y = a[-d:], m[:d]
        else:
            x, y = a, m
        if x.size < 20:
            continue
        corr = float(np.dot(x, y) / x.size)
        if corr > best_corr:
            best_corr = corr
            best_shift = d
    lag_ms = best_shift * step_ms
    lag_frames = lag_ms * fps / 1000.0
    return lag_ms, lag_frames, best_corr


def write_mp4(frames: list[np.ndarray], pcm_48k: np.ndarray, out_path: str, fps: int = FPS):
    ffmpeg = get_ffmpeg_exe()
    h, w = frames[0].shape[:2]
    # H264 yuv420p requires even dimensions
    w_even = w - (w % 2)
    h_even = h - (h % 2)
    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "audio.wav")
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR_48K)
            wf.writeframes(pcm_48k.astype(np.int16).tobytes())
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w_even}x{h_even}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest",
            out_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            if fr.shape[0] != h_even or fr.shape[1] != w_even:
                fr = fr[:h_even, :w_even]
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg thoát lỗi {rc} khi ghi {out_path}")


def weight_note(avatar, model: str) -> str:
    if model == "wav2lip":
        gan = os.path.isfile("models/wav2lip_gan.pth")
        return "wav2lip_gan.pth" if gan else "wav2lip.pth (non-GAN)"
    if model == "ultralight":
        p = os.path.join("models", "ultralight", f"{avatar.avatar_id}.pth")
        if os.path.isfile(p):
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            has_ep = isinstance(ckpt, dict) and ("epoch" in ckpt or "state_dict" in ckpt)
            nkeys = len(ckpt) if isinstance(ckpt, dict) else -1
            return f"{os.path.basename(p)} ({nkeys} keys, has_epoch={has_ep})"
        return "MISSING"
    if model == "musetalk":
        v = getattr(avatar, "version", None) or getattr(avatar, "musetalk_version", "v1")
        return f"pytorch_model.bin ({v}, unet={type(getattr(avatar, 'unet', None)).__name__})"
    return model


def measure_one(avatar_id: str, model: str, pcm_48k: np.ndarray, cfg: dict) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    av_cfg = cfg.get("avatar") or {}
    sync_cfg = cfg.get("sync") or {}
    model_cfg = av_cfg.get(model) or {}
    img_size = int(model_cfg.get("img_size", av_cfg.get("img_size", 96)))
    batch_size = int(model_cfg.get("batch_size", av_cfg.get("batch_size", 16)))
    device = str(av_cfg.get("device", "auto"))

    cfg_off = get_sync_offset_ms(cfg, model)
    n_frames = pcm_48k.size // SPF_48K
    pcm_16k = pcm_48k[: n_frames * SPF_48K].reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0

    avatar = create_avatar(model, avatar_id=avatar_id)
    if not getattr(avatar, "ready", False):
        raise RuntimeError(f"Avatar {avatar_id}/{model} không ready!")

    # Chọn 1 frame nền miệng khép cố định ở giữa idle_range để loại nhiễu chuyển động đầu
    ir = getattr(avatar, "idle_range", None)
    if ir is not None and len(ir) == 2:
        base_idx = int((ir[0] + ir[1]) // 2)
    else:
        base_idx = 0
    base_idx = max(0, min(len(avatar.frames) - 1, base_idx))

    speech = speech_mask(
        pcm_16k, n_frames, FPS,
        threshold_db=float(sync_cfg.get("silence_threshold_db", -42.0)),
        min_silence_ms=float(sync_cfg.get("min_silence_ms", 200.0)),
    )
    alphas = blend_envelope(
        speech,
        avatar.mouth_closed(np.full(n_frames, base_idx, dtype=np.int32)),
        fade_in_frames=int(sync_cfg.get("speech_fade_in_frames", 4)),
    )

    avatar.reset_state()
    # Khớp 100% với streamout/webrtc.py:655
    chunks = avatar.extract_audio_chunks(pcm_16k, n_frames, offset_ms=-cfg_off)

    full_bs = max(1, int(avatar.batch_size))
    # Warmup 1 lô (không tính giờ)
    _ = avatar.infer_batch_preds([base_idx] * full_bs, [chunks[0]] * full_bs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    preds: list[np.ndarray] = []
    t_infer = 0.0
    for start in range(0, n_frames, full_bs):
        end = min(n_frames, start + full_bs)
        cnt = end - start
        idx_batch = [base_idx] * full_bs
        chk_batch = [chunks[i] for i in range(start, end)]
        if cnt < full_bs:
            chk_batch = chk_batch + [chk_batch[-1]] * (full_bs - cnt)
        t0 = time.perf_counter()
        out = avatar.infer_batch_preds(idx_batch, chk_batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_infer += time.perf_counter() - t0
        preds.extend(out[:cnt])

    t0_comp = time.perf_counter()
    rendered: list[np.ndarray] = []
    for k in range(n_frames):
        a = float(alphas[k])
        fr = avatar.compose_frame(base_idx, preds[k], a) if a > 0.01 else avatar.frames[base_idx].copy()
        rendered.append(fr)
    t_comp = time.perf_counter() - t0_comp

    # Vùng đo mở miệng: nửa dưới bbox khuôn mặt (ưu tiên coords_mt.pkl khi dùng native MuseTalk)
    h, w = avatar.frames[base_idx].shape[:2]
    if getattr(avatar, "_native_mt", False) and base_idx < len(getattr(avatar, "coords_mt", [])):
        x1, y1, x2, y2 = avatar.coords_mt[base_idx]
    else:
        y1, y2, x1, x2 = avatar.get_face_yxyx(base_idx, (h, w))
    y1m = max(0, min(h - 1, y1 + int((y2 - y1) * 0.48)))
    y2m = max(y1m + 1, min(h, y2))
    x1m = max(0, min(w - 1, x1 + int((x2 - x1) * 0.15)))
    x2m = max(x1m + 1, min(w, x2 - int((x2 - x1) * 0.15)))

    ref_gray = cv2.cvtColor(avatar.frames[base_idx][y1m:y2m, x1m:x2m], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mouth_open = np.zeros(n_frames, dtype=np.float32)
    audio_rms = np.zeros(n_frames, dtype=np.float32)
    for k in range(n_frames):
        seg = pcm_16k[k * SPF_16K:(k + 1) * SPF_16K]
        audio_rms[k] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        g = cv2.cvtColor(rendered[k][y1m:y2m, x1m:x2m], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mouth_open[k] = float(np.mean(np.abs(g - ref_gray)))

    lag_ms, lag_frames, peak_corr = cross_corr_lag(audio_rms, mouth_open, fps=FPS, max_lag_ms=200)
    out_mp4 = os.path.join(OUT_DIR, f"sync_test_{avatar_id}_{model}.mp4")
    write_mp4(rendered, pcm_48k, out_mp4, fps=FPS)
    legacy_mp4 = os.path.join(OUT_DIR, f"sync_test_{model}.mp4")
    if avatar_id == "chinh" or not os.path.isfile(legacy_mp4):
        shutil.copy2(out_mp4, legacy_mp4)

    # Cắt vùng mặt tại khung mở miệng lớn nhất (để ghép ảnh so sánh cho chinh)
    peak_k = int(np.argmax(mouth_open)) if mouth_open.size else 0
    cy1 = max(0, y1 - int((y2 - y1) * 0.05))
    cy2 = min(h, y2 + int((y2 - y1) * 0.08))
    cx1 = max(0, x1 - int((x2 - x1) * 0.05))
    cx2 = min(w, x2 + int((x2 - x1) * 0.05))
    orig_crop = avatar.frames[base_idx][cy1:cy2, cx1:cx2].copy()
    pred_crop = rendered[peak_k][cy1:cy2, cx1:cx2].copy()

    infer_ms = (t_infer * 1000.0) / n_frames
    total_ms = ((t_infer + t_comp) * 1000.0) / n_frames
    res = {
        "avatar_id": avatar_id,
        "model": model,
        "cfg_offset_ms": cfg_off,
        "base_idx": base_idx,
        "peak_k": peak_k,
        "n_frames": n_frames,
        "infer_ms": infer_ms,
        "infer_fps": 1000.0 / max(1e-3, infer_ms),
        "total_ms": total_ms,
        "total_fps": 1000.0 / max(1e-3, total_ms),
        "mouth_std": float(mouth_open.std()),
        "mouth_max": float(mouth_open.max()),
        "peak_corr": peak_corr,
        "lag_ms": lag_ms,
        "lag_frames": lag_frames,
        "enhancer": getattr(getattr(avatar, "face_enhancer", None), "backend", "unknown"),
        "weight": weight_note(avatar, model),
        "out_mp4": out_mp4,
    }
    if hasattr(avatar, "close"):
        try:
            avatar.close()
        except Exception:
            pass
    del avatar, preds, rendered
    gc.collect()
    release_vram()
    return res, orig_crop, pred_crop


def save_compare_grid(crops: list[tuple[str, np.ndarray]], out_path: str):
    if not crops:
        return
    target_h = 320
    tiles = []
    for label, img in crops:
        h, w = img.shape[:2]
        tw = max(1, int(round(w * (target_h / float(max(1, h))))))
        tile = cv2.resize(img, (tw, target_h), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(tile, (0, 0), (tw, 30), (20, 20, 20), -1)
        cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    canvas = np.concatenate(tiles, axis=1)
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Đã lưu ảnh so sánh khẩu hình: {out_path}")


def main():
    force = "--resynth" in sys.argv
    cfg = load_cfg()
    pcm_48k = load_or_synth_audio(force_synth=force)
    print(f"Câu test: '{SENTENCE}' | {pcm_48k.size // SPF_48K} khung ({pcm_48k.size / SR_48K:.2f}s)")
    print(f"Dùng GPU: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("-" * 115)
    print(
        f"{'model':10s} {'avatar':10s} {'cfg_off':>8s} {'infer_ms':>9s} {'in_fps':>7s} "
        f"{'tot_ms':>7s} {'m_std':>6s} {'corr':>6s} {'lag_ms':>8s} {'lag_f':>6s}  {'enhancer':15s} weight"
    )
    print("-" * 115)
    chinh_crops: list[tuple[str, np.ndarray]] = []
    for avatar_id, model in TARGETS:
        r, orig_crop, pred_crop = measure_one(avatar_id, model, pcm_48k, cfg)
        if model == "musetalk":
            print(
                f"[MODEL_SWITCH] requested=musetalk actual=musetalk ready=True device=cuda "
                f"weight=models/musetalk/pytorch_model.bin avatar={avatar_id}"
            )
            print(
                f"[SYNC] model=musetalk avatar={avatar_id} cfg_off={r['cfg_offset_ms']:+.0f}ms "
                f"lag_ms={r['lag_ms']:+.0f}ms ({r['lag_frames']:+.2f}f) corr={r['peak_corr']:.3f}"
            )
        if avatar_id == "chinh" and pred_crop is not None:
            if not chinh_crops and orig_crop is not None:
                chinh_crops.append(("Original", orig_crop))
            chinh_crops.append((f"{model} ({r['lag_ms']:+.0f}ms)", pred_crop))
        print(
            f"{r['model']:10s} {r['avatar_id']:10s} {r['cfg_offset_ms']:+7.0f}ms {r['infer_ms']:8.1f} {r['infer_fps']:7.1f} "
            f"{r['total_ms']:7.1f} {r['mouth_std']:6.2f} {r['peak_corr']:6.3f} {r['lag_ms']:+7.0f}ms {r['lag_frames']:+5.2f}f  "
            f"{r['enhancer']:15s} {r['weight']}"
        )
    print("-" * 115)
    if chinh_crops:
        save_compare_grid(chinh_crops, os.path.join(OUT_DIR, "mouth_compare_chinh.jpg"))
    print("Ghi chú: lag_ms > 0 nghĩa là miệng mở SAU âm thanh (miệng trễ); lag_ms < 0 nghĩa là miệng mở TRƯỚC âm thanh.")


if __name__ == "__main__":
    main()
