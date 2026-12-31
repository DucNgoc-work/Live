"""Kiểm chứng căn chỉnh GỐC của MuseTalk (landmark[29] y=0.50 + blending.py expand=1.5)
so với cách crop cũ từ coords.json, kèm CodeFormer (w=0.65) và GFPGANv1.4 (CUDA ONNX).

Xuất:
  - debug_lip/mt_native_box_check.jpg  (đường y=0.50, trán, cằm của chinh & phuongloan)
  - debug_lip/mt_old_vs_native.jpg     (4 cột: old | native | native+CodeFormer | native+GFPGAN)

  venv\\Scripts\\python.exe scripts\\verify_musetalk_native.py
"""
import gc
import json
import os
import pickle
import time

import _common as c  # sets ROOT cwd, sys.path, utf-8 stdout
import cv2
import numpy as np
import torch
import yaml

from avatars.face_enhancer import FaceEnhancer
from avatars.musetalk_avatar import MuseTalkAvatar
from utils.avatar_prep import compute_face_yxyx
from utils.device import release_vram
from utils.speech_activity import blend_envelope, speech_mask

OUT_DIR = "debug_lip"
AUDIO_CACHE = os.path.join(OUT_DIR, "_av_lag_sentence_48k.npy")
FPS = 25
SPF_48K = 48000 // FPS
SPF_16K = 16000 // FPS


def mouth_laplacian(crop_bgr: np.ndarray) -> float:
    h, w = crop_bgr.shape[:2]
    y1, y2 = int(h * 0.56), int(h * 0.86)
    x1, x2 = int(w * 0.22), int(w * 0.78)
    roi = crop_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def cross_corr_lag(audio_rms: np.ndarray, mouth_open: np.ndarray, fps: int = FPS, max_lag_ms: int = 200):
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
    step_ms = 1000.0 / (fps * up)
    max_shift = int(round(max_lag_ms / step_ms))
    best_corr, best_shift = -1e9, 0
    for d in range(-max_shift, max_shift + 1):
        x, y = (a[:-d], m[d:]) if d > 0 else ((a[-d:], m[:d]) if d < 0 else (a, m))
        if x.size < 20:
            continue
        corr = float(np.dot(x, y) / x.size)
        if corr > best_corr:
            best_corr, best_shift = corr, d
    lag_ms = best_shift * step_ms
    return lag_ms, lag_ms * fps / 1000.0, best_corr


def save_box_check():
    tiles = []
    for aid in ("chinh", "phuongloan"):
        dp = os.path.join("data", "avatars", aid)
        img = cv2.imread(os.path.join(dp, "frames", "00000.jpg"))
        H, W = img.shape[:2]
        old_c = json.load(open(os.path.join(dp, "coords.json"), "r", encoding="utf-8"))[0]
        oy1, oy2, ox1, ox2 = compute_face_yxyx(old_c, (H, W))
        nx1, ny1, nx2, ny2 = pickle.load(open(os.path.join(dp, "coords_mt.pkl"), "rb"))[0]

        vis = img.copy()
        # Cũ (coords.json): đỏ
        cv2.rectangle(vis, (ox1, oy1), (ox2, oy2), (0, 0, 255), 2)
        oy_half = (oy1 + oy2) // 2
        cv2.line(vis, (ox1, oy_half), (ox2, oy_half), (0, 0, 255), 1)
        # Mới native (coords_mt.pkl): xanh lá + đường y=0.50 xanh ngọc
        cv2.rectangle(vis, (nx1, ny1), (nx2, ny2), (0, 255, 0), 2)
        ny_half = (ny1 + ny2) // 2
        cv2.line(vis, (nx1 - 30, ny_half), (nx2 + 30, ny_half), (255, 255, 0), 2)
        cv2.putText(vis, "y=0.50", (nx2 + 8, ny_half + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        # Cắt quanh đầu/cổ áo để nhìn rõ trán và cổ áo
        cy1 = max(0, min(oy1, ny1) - 60)
        cy2 = min(H, max(oy2, ny2) + 80)
        cx1 = max(0, min(ox1, nx1) - 80)
        cx2 = min(W, max(ox2, nx2) + 100)
        crop = vis[cy1:cy2, cx1:cx2]
        crop = cv2.resize(crop, (480, int(round(crop.shape[0] * 480.0 / crop.shape[1]))), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (0, 0), (480, 52), (18, 18, 18), -1)
        cv2.putText(crop, f"{aid} | RED=old({oy1}-{oy2}) GREEN=native({ny1}-{ny2})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(crop, f"old_y0.50={oy_half}  native_y0.50={ny_half} (nose bridge)", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 255, 255), 1)
        tiles.append(crop)

    th = max(t.shape[0] for t in tiles)
    padded = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)) for t in tiles]
    out_p = os.path.join(OUT_DIR, "mt_native_box_check.jpg")
    cv2.imwrite(out_p, np.concatenate(padded, axis=1), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Đã lưu ảnh kiểm tra khung y=0.50: {out_p}")


def run_avatar(aid: str, pcm_48k: np.ndarray, cfg: dict, force_legacy: bool):
    sync_cfg = cfg.get("sync") or {}
    per_model = sync_cfg.get("per_model") or {}
    mt_off = float(sync_cfg.get("audio_video_sync_offset") or 0.0) + float(per_model.get("musetalk") or 0.0)
    n_frames = pcm_48k.size // SPF_48K
    pcm_16k = pcm_48k[: n_frames * SPF_48K].reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0

    av = MuseTalkAvatar.__new__(MuseTalkAvatar)
    # Init with optional legacy flag before load_model
    av._force_legacy = force_legacy
    MuseTalkAvatar.__init__(av, avatar_id=aid)
    if force_legacy:
        av._native_mt = False
        av._force_legacy = True
        av._load_precomputed_latents()

    if not av.ready:
        raise RuntimeError(f"{aid} musetalk chưa ready!")
    ir = getattr(av, "idle_range", None)
    base_idx = int((ir[0] + ir[1]) // 2) if (ir and len(ir) == 2) else 0
    h, w = av.frames[base_idx].shape[:2]

    print(
        f"[MODEL_SWITCH] requested=musetalk actual=musetalk ready={av.ready} "
        f"native_mt={av._native_mt} device={av.device} weight=models/musetalk/pytorch_model.bin avatar={aid}"
    )

    av.reset_state()
    chunks = av.extract_audio_chunks(pcm_16k, n_frames, offset_ms=-mt_off)
    bs = max(1, int(av.batch_size))
    _ = av.infer_batch_preds([base_idx] * bs, [chunks[0]] * bs)
    torch.cuda.synchronize()

    preds = []
    t0 = time.perf_counter()
    for s in range(0, n_frames, bs):
        e = min(n_frames, s + bs)
        cnt = e - s
        chk = [chunks[i] for i in range(s, e)]
        if cnt < bs:
            chk = chk + [chk[-1]] * (bs - cnt)
        preds.extend(av.infer_batch_preds([base_idx] * bs, chk)[:cnt])
    torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0 / n_frames

    if av._native_mt and not force_legacy:
        x1, y1, x2, y2 = av.coords_mt[base_idx]
    else:
        y1, y2, x1, x2 = av.get_face_yxyx(base_idx, (h, w))
    fh, fw = y2 - y1, x2 - x1
    y1m = max(0, min(h - 1, y1 + int(fh * 0.48)))
    ref_gray = cv2.cvtColor(av.frames[base_idx][y1m:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)

    mouth_open = np.zeros(n_frames, dtype=np.float32)
    audio_rms = np.zeros(n_frames, dtype=np.float32)
    for k in range(n_frames):
        seg = pcm_16k[k * SPF_16K:(k + 1) * SPF_16K]
        audio_rms[k] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        fr = av.compose_frame(base_idx, preds[k], 1.0)
        g = cv2.cvtColor(fr[y1m:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mouth_open[k] = float(np.mean(np.abs(g - ref_gray)))

    lag_ms, lag_f, corr = cross_corr_lag(audio_rms, mouth_open)
    peak_k = int(np.argmax(mouth_open))
    print(f"  mode={'LEGACY' if force_legacy else 'NATIVE':6s} {aid:10s}: infer={infer_ms:.1f}ms/f lag={lag_ms:+.0f}ms ({lag_f:+.2f}f) corr={corr:.3f} peak_k={peak_k} m_std={mouth_open.std():.2f}")

    # Common display crop around native face box
    nx1, ny1, nx2, ny2 = pickle.load(open(os.path.join("data", "avatars", aid, "coords_mt.pkl"), "rb"))[base_idx]
    cy1, cy2 = max(0, ny1 - 24), min(h, ny2 + 28)
    cx1, cx2 = max(0, nx1 - 24), min(w, nx2 + 24)

    res_img = av.compose_frame(base_idx, preds[peak_k], 1.0)[cy1:cy2, cx1:cx2]
    pred_peak = preds[peak_k].copy()
    del av, preds
    gc.collect()
    release_vram()
    return res_img, pred_peak, base_idx, (cy1, cy2, cx1, cx2), infer_ms, lag_ms, corr


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    save_box_check()

    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8")) or {}
    pcm_48k = np.load(AUDIO_CACHE).astype(np.int16)

    # 1. Old legacy crop vs Native on chinh
    img_old, _, _, crop_box, old_ms, old_lag, old_corr = run_avatar("chinh", pcm_48k, cfg, force_legacy=True)
    img_nat, pred_nat, base_idx, crop_box, nat_ms, nat_lag, nat_corr = run_avatar("chinh", pcm_48k, cfg, force_legacy=False)

    # 2. CodeFormer (w=0.65) and GFPGANv1.4 ONNX on top of Native MuseTalk chinh
    cy1, cy2, cx1, cx2 = crop_box
    av_nat = MuseTalkAvatar(avatar_id="chinh")
    cf = FaceEnhancer(device="cuda", mode="codeformer", weight=0.65, mouth_only=True)
    av_nat.face_enhancer = cf
    t0 = time.perf_counter()
    img_cf = av_nat.compose_frame(base_idx, pred_nat, 1.0)[cy1:cy2, cx1:cx2]
    cf_ms = (time.perf_counter() - t0) * 1000.0
    cf.release()

    gf = FaceEnhancer(device="cuda", mode="gfpgan", weight=0.65, mouth_only=True)
    av_nat.face_enhancer = gf
    t0 = time.perf_counter()
    img_gf = av_nat.compose_frame(base_idx, pred_nat, 1.0)[cy1:cy2, cx1:cx2]
    gf_ms = (time.perf_counter() - t0) * 1000.0
    gf.release()
    av_nat.release()
    del av_nat
    gc.collect()
    release_vram()

    # 3. Measure native on phuongloan too
    run_avatar("phuongloan", pcm_48k, cfg, force_legacy=False)

    cols = [
        ("Old coords.json", img_old),
        ("Native lm29+blend", img_nat),
        (f"Native+CodeFormer", img_cf),
        (f"Native+GFPGAN1.4", img_gf),
    ]
    tile_w, tile_h = 270, 320
    header_h = 34
    canvas = np.full((header_h + tile_h, len(cols) * tile_w, 3), 24, dtype=np.uint8)
    print("\n=== LAPLACIAN VÙNG MIỆNG (mt_old_vs_native.jpg) ===")
    for i, (label, im) in enumerate(cols):
        lp = mouth_laplacian(im)
        print(f"  {label:20s}: lap={lp:.1f}")
        tile = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
        cv2.putText(canvas, label, (i * tile_w + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (140, 26), (15, 15, 15), -1)
        cv2.putText(tile, f"lap={lp:.1f}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 160), 1, cv2.LINE_AA)
        canvas[header_h:, i * tile_w:(i + 1) * tile_w] = tile
    out_cmp = os.path.join(OUT_DIR, "mt_old_vs_native.jpg")
    cv2.imwrite(out_cmp, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Đã lưu ảnh so sánh: {out_cmp} (CodeFormer compose={cf_ms:.0f}ms, GFPGAN compose={gf_ms:.0f}ms)")


if __name__ == "__main__":
    main()
