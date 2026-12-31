"""Xuất ảnh so sánh độ nét răng/môi MuseTalk cho nhân vật chinh:
2 hàng (khép miệng | mở miệng hở răng) × 4 cột (01_orig | 02_raw_musetalk_256 | 03_after_mask_unsharp | 04_after_gfpgan),
in rõ chỉ số Laplacian vùng miệng ở từng ô.

  venv\\Scripts\\python.exe scripts\\export_sharpness_compare.py
"""
import gc
import os

import _common as c  # sets ROOT cwd, sys.path, utf-8 stdout
import cv2
import numpy as np
import torch
import yaml

from avatars import create_avatar
from avatars.face_enhancer import FaceEnhancer
from utils.device import release_vram
from utils.speech_activity import blend_envelope, speech_mask

OUT_DIR = "debug_lip"
AUDIO_CACHE = os.path.join(OUT_DIR, "_av_lag_sentence_48k.npy")
FPS = 25
SPF_48K = 48000 // FPS


def mouth_laplacian(crop_bgr: np.ndarray) -> float:
    h, w = crop_bgr.shape[:2]
    y1, y2 = int(h * 0.56), int(h * 0.86)
    x1, x2 = int(w * 0.22), int(w * 0.78)
    roi = crop_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    sync_cfg = cfg.get("sync") or {}
    per_model = sync_cfg.get("per_model") or {}
    mt_off = float(sync_cfg.get("audio_video_sync_offset") or 0.0) + float(per_model.get("musetalk") or 0.0)

    pcm_48k = np.load(AUDIO_CACHE).astype(np.int16)
    n_frames = pcm_48k.size // SPF_48K
    pcm_16k = pcm_48k[: n_frames * SPF_48K].reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0

    av = create_avatar("musetalk", avatar_id="chinh")
    if not getattr(av, "ready", False):
        raise RuntimeError("chinh / musetalk chưa ready!")

    ir = getattr(av, "idle_range", None)
    base_idx = int((ir[0] + ir[1]) // 2) if (ir and len(ir) == 2) else 0
    h, w = av.frames[base_idx].shape[:2]
    y1, y2, x1, x2 = av.get_face_yxyx(base_idx, (h, w))
    fh, fw = y2 - y1, x2 - x1

    # Chạy cả câu để chọn khung mở miệng lớn nhất
    av.reset_state()
    chunks = av.extract_audio_chunks(pcm_16k, n_frames, offset_ms=-mt_off)
    silent_chunk = av.extract_audio_chunks(np.zeros(16000, dtype=np.float32), 1)[0]

    bs = max(1, int(av.batch_size))
    preds = []
    for s in range(0, n_frames, bs):
        e = min(n_frames, s + bs)
        cnt = e - s
        chk = [chunks[i] for i in range(s, e)]
        if cnt < bs:
            chk = chk + [chk[-1]] * (bs - cnt)
        preds.extend(av.infer_batch_preds([base_idx] * bs, chk)[:cnt])

    silent_pred = av.infer_batch_preds([base_idx] * bs, [silent_chunk] * bs)[0]

    speech = speech_mask(
        pcm_16k, n_frames, FPS,
        threshold_db=float(sync_cfg.get("silence_threshold_db", -42.0)),
        min_silence_ms=float(sync_cfg.get("min_silence_ms", 200.0)),
    )
    alphas = blend_envelope(
        speech,
        av.mouth_closed(np.full(n_frames, base_idx, dtype=np.int32)),
        fade_in_frames=int(sync_cfg.get("speech_fade_in_frames", 4)),
    )

    y1m = max(0, min(h - 1, y1 + int(fh * 0.48)))
    ref_gray = cv2.cvtColor(av.frames[base_idx][y1m:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    best_k, best_diff = 0, -1.0
    for k in range(n_frames):
        if alphas[k] < 0.85:
            continue
        fr = av.compose_frame(base_idx, preds[k], 1.0)
        g = cv2.cvtColor(fr[y1m:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = float(np.mean(np.abs(g - ref_gray)))
        if d > best_diff:
            best_diff, best_k = d, k

    open_pred = preds[best_k]

    # Nạp riêng GFPGANv1.4.onnx (CUDA) để đối chứng cột 04_after_gfpgan
    gfpgan = FaceEnhancer(device="cuda", mode="gfpgan", weight=0.65, mouth_only=True)
    has_gfp = gfpgan.is_neural

    cy1 = max(0, y1 - int(fh * 0.04))
    cy2 = min(h, y2 + int(fh * 0.08))
    cx1 = max(0, x1 - int(fw * 0.04))
    cx2 = min(w, x2 + int(fw * 0.04))

    rows_data = [
        ("Closed", silent_pred),
        (f"Open k={best_k}", open_pred),
    ]

    orig_full = av.frames[base_idx].copy()
    orig_crop = orig_full[cy1:cy2, cx1:cx2]

    grid_rows = []
    print("=== CHỈ SỐ LAPLACIAN VÙNG MIỆNG (chinh / MuseTalk) ===")
    col_names = ["01_orig", "02_raw_musetalk_256", "03_after_mask_unsharp"] + (["04_after_gfpgan"] if has_gfp else [])
    print(f"  {'Row':12s} " + " ".join(f"{c:>22s}" for c in col_names))

    for row_label, pred_face in rows_data:
        raw_up = av._pred_to_box(pred_face, base_idx, (y1, y2, x1, x2))
        raw_full = orig_full.copy()
        raw_full[y1:y2, x1:x2] = raw_up
        raw_crop = raw_full[cy1:cy2, cx1:cx2]

        # 03: mask + L-only lab + Thresholded Y-Unsharp (config.yaml: face_enhance=unsharp, strength=0.38)
        av.face_enhancer = FaceEnhancer(device="cuda", mode="unsharp", mouth_only=True)
        unsharp_full = av.compose_frame(base_idx, pred_face, 1.0)
        unsharp_crop = unsharp_full[cy1:cy2, cx1:cx2]

        tiles = [
            ("01_orig", orig_crop),
            ("02_raw_256", raw_crop),
            ("03_mask+unsharp", unsharp_crop),
        ]
        if has_gfp:
            # 04: GFPGAN ONNX trên toàn ảnh mặt (has_aligned=False) + mouth_only feather
            av.face_enhancer = gfpgan
            gfp_full = av.compose_frame(base_idx, pred_face, 1.0)
            gfp_crop = gfp_full[cy1:cy2, cx1:cx2]
            tiles.append(("04_gfpgan_onnx", gfp_crop))

        laps = [mouth_laplacian(im) for _, im in tiles]
        print(f"  {row_label:12s} " + " ".join(f"{lp:22.1f}" for lp in laps))
        grid_rows.append((row_label, list(zip([t[0] for t in tiles], [t[1] for t in tiles], laps))))

    gfpgan.release()
    del av, preds
    gc.collect()
    release_vram()

    # Render ảnh ghép sharpness_compare_musetalk.jpg
    tile_h, tile_w = 270, 250
    header_h, label_w = 34, 110
    n_cols = len(col_names)
    canvas = np.full((header_h + len(grid_rows) * tile_h, label_w + n_cols * tile_w, 3), 24, dtype=np.uint8)
    for ci, cname in enumerate(col_names):
        cv2.putText(canvas, cname, (label_w + ci * tile_w + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    for ri, (rlabel, items) in enumerate(grid_rows):
        ry = header_h + ri * tile_h
        cv2.putText(canvas, rlabel, (8, ry + tile_h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 220, 255), 2, cv2.LINE_AA)
        for ci, (_, im, lp) in enumerate(items):
            cx = label_w + ci * tile_w
            tile = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(tile, (0, 0), (145, 26), (15, 15, 15), -1)
            cv2.putText(tile, f"lap={lp:.1f}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 160), 1, cv2.LINE_AA)
            canvas[ry:ry + tile_h, cx:cx + tile_w] = tile

    out_path = os.path.join(OUT_DIR, "sharpness_compare_musetalk.jpg")
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Đã lưu ảnh đối chứng độ nét: {out_path}")


if __name__ == "__main__":
    main()
