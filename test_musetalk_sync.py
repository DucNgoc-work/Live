"""Bước 1: Test offline độc lập (không qua WebRTC) cho MuseTalkAvatar trên nhân vật 'phuongloan'.

Chạy:
  .\\venv\\Scripts\\python.exe test_musetalk_sync.py

Xuất ra:
  - debug_musetalk_out.mp4 (H.264 25 FPS + AAC 48kHz mono)
  - debug_musetalk_audio.wav (48kHz mono int16)
  - Kiểm tra 4 lỗi kinh điển của MuseTalk + đo tương quan chéo (cross-correlation lag) giữa miệng và RMS audio.
"""
import asyncio
import json
import os
import subprocess
import time

import cv2
import numpy as np
import torch

from avatars.musetalk_avatar import MuseTalkAvatar
from tts.xtts import XTTSTTS
from utils.audio import (
    _resolve_ffmpeg_exe,
    sanitize_pcm16_for_webrtc,
    save_wav_pcm16,
    trim_silence_pcm,
)

AVATAR_ID = "phuongloan"
REF_WAV = os.path.join("data", "avatars", AVATAR_ID, "ref.wav")
SOURCE_MP4 = os.path.join("data", "avatars", AVATAR_ID, "source.mp4")
OUT_WAV = "debug_musetalk_audio.wav"
OUT_RAW_MP4 = "debug_musetalk_raw.mp4"
OUT_MP4 = "debug_musetalk_out.mp4"
OUT_STRIP = os.path.join(
    r"C:\Users\ADMIN\.gemini\antigravity\brain\4e6a115b-f9d5-401a-a776-66fee7e17a99\scratch",
    "debug_phuongloan_offline_strip.png",
)
FPS = 25
SR_OUT = 48000
SR_WHISPER = 16000
SAMPLES_PER_FRAME_48K = SR_OUT // FPS  # 1920
SAMPLES_PER_FRAME_16K = SR_WHISPER // FPS  # 640

TEXT = (
    "Xin chào các bạn, hôm nay Phương Loan rất vui được giới thiệu sản phẩm mới "
    "cùng mọi người nhé."
)


def _check_source_assets():
    print("\n=== [CHECK A] KIỂM TRA TÀI NGUYÊN GỐC CỦA PHƯƠNG LOAN ===")
    avatar_dir = os.path.join("data", "avatars", AVATAR_ID)
    files = sorted(os.listdir(avatar_dir)) if os.path.isdir(avatar_dir) else []
    print(f"Thư mục {avatar_dir}: {files}")

    cap = cv2.VideoCapture(SOURCE_MP4)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    src_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    print(f"source.mp4: {src_w}x{src_h}, fps={src_fps:.3f}, frames={src_cnt}, dur={src_cnt/max(src_fps,1e-6):.3f}s")

    has_latents = os.path.isfile(os.path.join(avatar_dir, "latents.pt"))
    has_masks = os.path.isfile(os.path.join(avatar_dir, "blend_masks.npz"))
    print(f"latents.pt: {'CÓ' if has_latents else 'THIẾU (phải encode VAE động!)'}")
    print(f"blend_masks.npz: {'CÓ' if has_masks else 'THIẾU (dùng elip mặc định)'}")

    coords_path = os.path.join(avatar_dir, "coords.json")
    if os.path.isfile(coords_path):
        with open(coords_path, "r", encoding="utf-8") as f:
            coords = json.load(f)
        print(f"coords.json: {len(coords)} hộp | mẫu đầu={coords[0]} | mẫu giữa={coords[len(coords)//2]}")
    else:
        print("coords.json: THIẾU!")


def _check_color_and_norm(av: MuseTalkAvatar):
    print("\n=== [CHECK 3] THỨ TỰ KÊNH MÀU (BGR↔RGB) & CHUẨN HÓA TENSOR ===")
    f0 = av.frames[0]
    y1, y2, x1, x2 = av.get_face_yxyx(0, f0.shape[:2])
    crop = f0[y1:y2, x1:x2]
    face_256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
    print(f"Hộp cắt mặt frame 0 (y1,y2,x1,x2)={(y1,y2,x1,x2)} -> kích thước=({y2-y1}x{x2-x1}), tỉ lệ H/W={(y2-y1)/max(1,x2-x1):.3f}")

    # Kiểm tra trực tiếp VAE.preprocess_img
    t_masked = av.vae.preprocess_img(face_256, half_mask=True)
    t_ref = av.vae.preprocess_img(face_256, half_mask=False)
    # Kiểm tra đảo kênh BGR -> RGB bằng cách so sánh mean kênh 0 vs 2
    bgr_mean = face_256.astype(np.float32).mean(axis=(0, 1))
    rgb_t_mean = ((t_ref[0].detach().cpu().float().numpy() * 0.5 + 0.5) * 255.0).mean(axis=(1, 2))
    lower_half_min = float(t_masked[0, :, 128:, :].min().item())
    lower_half_max = float(t_masked[0, :, 128:, :].max().item())

    print(f"face_256 BGR mean: B={bgr_mean[0]:.1f}, G={bgr_mean[1]:.1f}, R={bgr_mean[2]:.1f}")
    print(f"VAE ref tensor range: [{t_ref.min().item():.3f}, {t_ref.max().item():.3f}] (chuẩn kỳ vọng: [-1, 1])")
    print(f"VAE ref tensor RGB mean (sau inverse norm): R={rgb_t_mean[0]:.1f}, G={rgb_t_mean[1]:.1f}, B={rgb_t_mean[2]:.1f}")
    print(f"VAE masked lower-half range: [{lower_half_min:.3f}, {lower_half_max:.3f}] (chuẩn kỳ vọng: -1.0)")

    # So sánh độ khớp BGR->RGB và kiểm tra decode_latents trả BGR
    with torch.inference_mode():
        lat_ref = av.vae.encode_latents(t_ref)
        dec = av.vae.decode_latents(lat_ref)[0]
    dec_mean = dec.astype(np.float32).mean(axis=(0, 1))
    print(f"VAE decode_latents shape={dec.shape}, dtype={dec.dtype}, range=[{dec.min()}, {dec.max()}]")
    print(f"VAE decode BGR mean: B={dec_mean[0]:.1f}, G={dec_mean[1]:.1f}, R={dec_mean[2]:.1f} (phải sát BGR mean gốc)")
    rgb_ok = abs(rgb_t_mean[0] - bgr_mean[2]) < 1.5 and abs(rgb_t_mean[2] - bgr_mean[0]) < 1.5
    norm_ok = t_ref.min().item() >= -1.01 and t_ref.max().item() <= 1.01 and abs(lower_half_max + 1.0) < 1e-3
    dec_ok = abs(dec_mean[0] - bgr_mean[0]) < 8.0 and abs(dec_mean[2] - bgr_mean[2]) < 8.0
    print(f"KẾT LUẬN KÊNH MÀU/NORM: RGB_match={rgb_ok}, norm_[-1,1]_halfmask={norm_ok}, decode_BGR={dec_ok}")


def _check_whisper_and_ratios(av: MuseTalkAvatar, pcm_48k: np.ndarray, pcm_16k: np.ndarray, n_frames: int):
    print("\n=== [CHECK 1 & 2] WHISPER CONTEXT WINDOW & TỶ LỆ KHUNG HÌNH ===")
    dur_48k = pcm_48k.size / float(SR_OUT)
    dur_16k = pcm_16k.size / float(SR_WHISPER)
    print(f"pcm_48k: {pcm_48k.size} mẫu ({dur_48k:.3f}s) | pcm_16k: {pcm_16k.size} mẫu ({dur_16k:.3f}s)")
    print(f"n_frames mục tiêu (25 FPS): {n_frames} | int(dur*25)={int(dur_48k*25)} | round(dur*25)={round(dur_48k*25)}")

    # Kiểm tra raw audio2feat trên toàn câu (50Hz)
    t0 = time.perf_counter()
    raw_feat = av.whisper.audio2feat(pcm_16k)
    t_raw = (time.perf_counter() - t0) * 1000.0
    print(f"raw Whisper audio2feat(full): shape={raw_feat.shape} (50Hz x 5 hidden layers x 384), time={t_raw:.1f}ms")
    print(f"Chú ý: mỗi frame video 25 FPS = 50/25 = 2 feature bước 50Hz; cửa sổ [2,2] lấy 10 bước -> (50, 384)")

    # Kiểm tra extract_whisper_chunks của MuseTalkAvatar (đã pad_lead=1280 mẫu = 80ms)
    t0 = time.perf_counter()
    chunks = av.extract_whisper_chunks(pcm_16k, n_frames)
    t_ch = (time.perf_counter() - t0) * 1000.0
    print(f"extract_whisper_chunks(n_frames={n_frames}): len={len(chunks)}, chunk[0].shape={chunks[0].shape}, time={t_ch:.1f}ms")
    print(f"Khớp số lượng chunks == n_frames: {len(chunks) == n_frames}")
    print(
        "CẢNH BÁO CODE CŨ: đường get_frame() vẫn cắt cửa sổ ngắn 400ms (không đủ ngữ cảnh cả câu), "
        "còn extract_whisper_chunks() cắt lát cứng 25s không overlap khi audio > 28s."
    )
    return chunks, t_ch


def _compute_cross_corr(rms_per_frame: np.ndarray, mouth_motion: np.ndarray, max_lag: int = 6):
    print("\n=== [SYNC ANALYSIS] TƯƠNG QUAN CHÉO (AUDIO RMS vs BIẾN THIÊN VÙNG MIỆNG) ===")
    a = rms_per_frame.astype(np.float64)
    m = mouth_motion.astype(np.float64)
    a = (a - a.mean()) / (a.std() + 1e-8)
    m = (m - m.mean()) / (m.std() + 1e-8)

    best_lag = 0
    best_r = -2.0
    for lag in range(-max_lag, max_lag + 1):
        # lag > 0 nghĩa là miệng phản ứng TRỄ hơn audio `lag` khung (+lag*40ms)
        if lag > 0:
            x, y = a[:-lag], m[lag:]
        elif lag < 0:
            x, y = a[-lag:], m[:lag]
        else:
            x, y = a, m
        r = float(np.dot(x, y) / max(1, len(x)))
        tag = f"  lag={lag:+2d} ({lag*40:+4d}ms): corr={r:+.3f}"
        if lag == 0:
            tag += "  <-- (0ms)"
        print(tag)
        if r > best_r:
            best_r = r
            best_lag = lag
    print(f"=> ĐỈNH TƯƠNG QUAN: lag={best_lag:+d} khung ({best_lag*40:+d}ms), corr={best_r:+.3f}")
    return best_lag, best_r


async def main():
    _check_source_assets()

    print("\n=== [TTS] SINH AUDIO ~5s BẰNG XTTS/VIENEU (phuongloan/ref.wav) ===")
    if not os.path.isfile(REF_WAV):
        raise FileNotFoundError(f"Không tìm thấy {REF_WAV}")
    t_tts0 = time.perf_counter()
    tts = XTTSTTS(speaker_wav=REF_WAV)
    pcm_raw = await tts.synthesize_pcm(TEXT, voice=REF_WAV, target_rate=SR_OUT)
    t_tts = (time.perf_counter() - t_tts0) * 1000.0
    print(f"TTS backend={tts.get_active_backend()} | raw dur={pcm_raw.size/SR_OUT:.3f}s | peak={np.max(np.abs(pcm_raw))} | time={t_tts:.0f}ms")

    trimmed = trim_silence_pcm(pcm_raw, sample_rate=SR_OUT, threshold_db=-38.0, pad_ms=40)
    pcm_48k = sanitize_pcm16_for_webrtc(trimmed, sample_rate=SR_OUT, target_peak=0.88, fade_ms=5.0)
    rem = pcm_48k.size % SAMPLES_PER_FRAME_48K
    if rem:
        pcm_48k = np.pad(pcm_48k, (0, SAMPLES_PER_FRAME_48K - rem))
    n_frames = pcm_48k.size // SAMPLES_PER_FRAME_48K
    pcm_16k = pcm_48k.reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0
    save_wav_pcm16(OUT_WAV, pcm_48k, sample_rate=SR_OUT)
    print(f"Audio chuẩn hóa: {pcm_48k.size} mẫu ({pcm_48k.size/SR_OUT:.3f}s) = {n_frames} khung @ {FPS} FPS -> {OUT_WAV}")

    print("\n=== [MODEL] NẠP MUSETALKAVATAR (phuongloan, FP16 CUDA) ===")
    av = MuseTalkAvatar(avatar_id=AVATAR_ID, fps=FPS)
    assert av.unet is not None and av.vae is not None and av.whisper is not None, "MuseTalk không nạp đủ trọng số!"
    print(f"Device={av.device}, dtype={av.dtype}, batch_size={av.batch_size}, latents_vram={av._latents_vram is not None}")

    _check_color_and_norm(av)
    aud_chunks, t_wh = _check_whisper_and_ratios(av, pcm_48k, pcm_16k, n_frames)

    # Tính RMS 40ms của audio cho từng khung
    rms_arr = np.zeros(n_frames, dtype=np.float32)
    for k in range(n_frames):
        s16 = pcm_16k[k * SAMPLES_PER_FRAME_16K : (k + 1) * SAMPLES_PER_FRAME_16K]
        rms_arr[k] = float(np.sqrt(np.mean(s16 ** 2))) if s16.size else 0.0

    # Tạo dự đoán im lặng cho khung 0 để làm mốc đo biên độ mở miệng
    sil_16k = np.zeros(16000, dtype=np.float32)
    sil_chunks = av.extract_whisper_chunks(sil_16k, 1)
    sil_pred_0 = av.infer_batch_preds([0], sil_chunks[:1])[0]

    # Render toàn bộ N khung thật (stride=1, KHÔNG nội suy) qua MuseTalkAvatar
    print(f"\n=== [RENDER OFFLINE] RENDER {n_frames} KHUNG THẬT (stride=1, bs={av.batch_size}) ===")
    base_indices = av.reserve_frame_sequence(n_frames)
    bs = av.batch_size
    all_preds: list[np.ndarray] = []

    t_inf0 = time.perf_counter()
    for b_start in range(0, n_frames, bs):
        b_end = min(n_frames, b_start + bs)
        b_fidxs = base_indices[b_start:b_end]
        b_auds = aud_chunks[b_start:b_end]
        preds = av.infer_batch_preds(b_fidxs, b_auds)
        all_preds.extend(preds)
    torch.cuda.synchronize()
    t_inf_total = (time.perf_counter() - t_inf0) * 1000.0
    ms_inf_cold = t_inf_total / float(n_frames)
    print(f"Lượt 1 (bao gồm VAE encode on-the-fly nếu thiếu latents.pt): {t_inf_total:.1f}ms ({ms_inf_cold:.1f} ms/frame, {1000/ms_inf_cold:.2f} FPS)")

    # Đo lượt 2 (16 khung sau khi latent đã cache trên VRAM) để biết tốc độ thực khi có latents.pt
    n_warm = min(16, n_frames)
    t_w0 = time.perf_counter()
    for b_start in range(0, n_warm, bs):
        b_end = min(n_warm, b_start + bs)
        _ = av.infer_batch_preds(base_indices[b_start:b_end], aud_chunks[b_start:b_end])
    torch.cuda.synchronize()
    t_warm_total = (time.perf_counter() - t_w0) * 1000.0
    ms_inf_cached = t_warm_total / float(n_warm)
    print(f"Lượt 2 (latent đã nằm trên VRAM, {n_warm} khung): {t_warm_total:.1f}ms ({ms_inf_cached:.1f} ms/frame, {1000/ms_inf_cached:.2f} FPS)")

    # Đo compose_frame và ghi video thô 25 FPS
    h0, w0 = av.frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_RAW_MP4, fourcc, float(FPS), (w0, h0))
    if not writer.isOpened():
        raise RuntimeError(f"Không mở được VideoWriter cho {OUT_RAW_MP4}")

    t_comp0 = time.perf_counter()
    mouth_motion = np.zeros(n_frames, dtype=np.float32)
    sample_indices = sorted(set([0, n_frames // 8, n_frames // 4, n_frames // 2, 3 * n_frames // 4, n_frames - 1]))
    # Tìm thêm 2 khung biên độ miệng lớn nhất và nhỏ nhất
    for k in range(n_frames):
        pred = all_preds[k]
        # So sánh vùng miệng (150:230, 70:186) với khung gốc được resize 256x256 của chính frame k
        fk = av.frames[base_indices[k]]
        y1, y2, x1, x2 = av.get_face_yxyx(base_indices[k], fk.shape[:2])
        orig_256 = cv2.resize(fk[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA)
        mouth_diff_orig = float(
            np.mean(np.abs(pred[150:230, 70:186].astype(np.float32) - orig_256[150:230, 70:186].astype(np.float32)))
        )
        # Đo độ mở miệng tương đối dựa trên tối vùng khoang miệng + diff với dự đoán im lặng
        gray_m = cv2.cvtColor(pred[155:225, 78:178], cv2.COLOR_BGR2GRAY).astype(np.float32)
        dark_ratio = float(np.mean(gray_m < 65.0))
        mouth_motion[k] = mouth_diff_orig * 0.5 + dark_ratio * 20.0

        composed = av.compose_frame(base_indices[k], pred, blend_alpha=1.0)
        writer.write(composed)
    writer.release()
    t_comp_total = (time.perf_counter() - t_comp0) * 1000.0
    ms_comp = t_comp_total / float(n_frames)
    print(f"compose_frame + write: {t_comp_total:.1f}ms ({ms_comp:.2f} ms/frame)")
    print(f"TỔNG CHI PHÍ MỖI KHUNG (cached VRAM + compose): {ms_inf_cached + ms_comp:.1f} ms/frame ({1000/(ms_inf_cached+ms_comp):.2f} FPS)")
    print(f"TỔNG CHI PHÍ MỖI KHUNG (cold VAE + compose):    {ms_inf_cold + ms_comp:.1f} ms/frame ({1000/(ms_inf_cold+ms_comp):.2f} FPS)")
    print(f"VRAM peak: {torch.cuda.max_memory_allocated()/1e6:.1f} MB")

    # Ghép video + audio bằng FFmpeg chuẩn H.264 + AAC
    ffmpeg_exe = _resolve_ffmpeg_exe()
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy ffmpeg để ghép debug_musetalk_out.mp4!")
    cmd = [
        ffmpeg_exe, "-y", "-v", "error",
        "-i", OUT_RAW_MP4,
        "-i", OUT_WAV,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR_OUT), "-ac", "1",
        "-shortest",
        OUT_MP4,
    ]
    subprocess.run(cmd, check=True)
    if os.path.isfile(OUT_RAW_MP4):
        os.remove(OUT_RAW_MP4)

    # Kiểm tra lại file xuất ra
    cap_out = cv2.VideoCapture(OUT_MP4)
    out_fps = float(cap_out.get(cv2.CAP_PROP_FPS) or 0.0)
    out_cnt = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_frames_map = {}
    pick_set = set(sample_indices + [int(np.argmax(mouth_motion)), int(np.argmin(rms_arr[4:-4]) + 4) if n_frames > 10 else 0])
    idx = 0
    while True:
        ret, fr = cap_out.read()
        if not ret:
            break
        if idx in pick_set:
            out_frames_map[idx] = fr
        idx += 1
    cap_out.release()

    vid_dur = out_cnt / max(out_fps, 1e-6)
    aud_dur = pcm_48k.size / float(SR_OUT)
    print("\n=== [OUTPUT VERIFICATION] debug_musetalk_out.mp4 ===")
    print(f"File: {os.path.abspath(OUT_MP4)} ({os.path.getsize(OUT_MP4)/1024:.1f} KB)")
    print(f"Video: {out_cnt} frames @ {out_fps:.2f} FPS -> {vid_dur:.3f}s")
    print(f"Audio: {pcm_48k.size} mẫu @ {SR_OUT} Hz -> {aud_dur:.3f}s")
    print(f"Độ lệch thời lượng |video - audio|: {abs(vid_dur - aud_dur)*1000:.2f} ms")

    # Lưu strip ảnh ghép để kiểm tra trực quan
    os.makedirs(os.path.dirname(OUT_STRIP), exist_ok=True)
    tiles = []
    for k in sorted(out_frames_map.keys())[:8]:
        fr = out_frames_map[k]
        y1, y2, x1, x2 = av.get_face_yxyx(base_indices[min(k, n_frames - 1)], fr.shape[:2])
        cy1 = max(0, y1 - 15)
        cy2 = min(fr.shape[0], y2 + 20)
        cx1 = max(0, x1 - 15)
        cx2 = min(fr.shape[1], x2 + 15)
        crop = cv2.resize(fr[cy1:cy2, cx1:cx2], (220, 260))
        cv2.putText(crop, f"k={k} r={rms_arr[min(k, n_frames-1)]:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
        tiles.append(crop)
    if tiles:
        cv2.imwrite(OUT_STRIP, np.hstack(tiles))
        print(f"Đã lưu ảnh ghép kiểm tra: {OUT_STRIP} ({len(tiles)} khung)")

    _compute_cross_corr(rms_arr, mouth_motion, max_lag=6)

    # Ghi nhận thêm thông tin về độ lệch màu của khung im lặng để xác nhận
    sil_diff = float(np.mean(np.abs(sil_pred_0.astype(np.float32) - cv2.resize(av.frames[0][av.get_face_yxyx(0, av.frames[0].shape[:2])[0]:av.get_face_yxyx(0, av.frames[0].shape[:2])[1], av.get_face_yxyx(0, av.frames[0].shape[:2])[2]:av.get_face_yxyx(0, av.frames[0].shape[:2])[3]], (256, 256)).astype(np.float32))))
    print(f"Khác biệt trung bình toàn mặt (sil_pred_0 vs orig_0): {sil_diff:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
