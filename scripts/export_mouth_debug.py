"""Tái tạo mouth_geom.npz (v8) cho toàn bộ nhân vật và xuất 4 ảnh PNG kiểm chứng
(01_orig, 02_raw_model, 03_mask_overlay, 04_final_blended) cho khung há miệng mở rộng.

  venv\\Scripts\\python.exe scripts\\export_mouth_debug.py
"""
import gc
import os
import shutil
import sys

import _common as c
import cv2
import numpy as np
import torch
import yaml

from avatars import create_avatar
from utils.device import release_vram
from utils.mouth_geometry import VERSION, load_or_compute
from utils.speech_activity import blend_envelope, speech_mask

OUT_ROOT = "debug_lip"
AUDIO_CACHE = os.path.join(OUT_ROOT, "_av_lag_sentence_48k.npy")
FPS = 25
SPF_48K = 48000 // FPS
SPF_16K = 16000 // FPS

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


def print_weights_summary():
    print("=== TRỌNG SỐ THỰC TẾ TRÊN PC ===")
    for p in (
        "models/wav2lip.pth",
        "models/wav2lip_gan.pth",
        "models/wav2lip256.pth",
        "models/musetalk/pytorch_model.bin",
        "models/musetalk/musetalk.json",
        "models/ultralight/chinh.pth",
        "models/gfpgan/GFPGANv1.4.pth",
        "models/gfpgan/GFPGANv1.4.onnx",
    ):
        if os.path.isfile(p):
            mb = os.path.getsize(p) / (1024 * 1024)
            extra = ""
            if p.endswith("chinh.pth"):
                ck = torch.load(p, map_location="cpu", weights_only=False)
                has_ep = isinstance(ck, dict) and ("epoch" in ck or "state_dict" in ck)
                extra = f" | {len(ck) if isinstance(ck, dict) else 0} keys, has_epoch={has_ep}"
            print(f"  [CÓ]    {p:38s} {mb:6.1f} MB{extra}")
        else:
            print(f"  [KHÔNG] {p}")


def rebuild_all_mouth_geom():
    print(f"\n=== TÁI TẠO mouth_geom.npz (VERSION={VERSION}) ===")
    for aid in c.list_avatars():
        dp = os.path.join("data", "avatars", aid)
        mg_p = os.path.join(dp, "mouth_geom.npz")
        if os.path.isfile(mg_p):
            os.remove(mg_p)
        av = create_avatar("wav2lip", avatar_id=aid)
        shape = av._mouth_geom[0].shape if av._mouth_geom is not None else None
        print(f"  {aid:11s}: mouth_geom={shape}")
        del av
        gc.collect()
        release_vram()


def export_one(avatar_id: str, model: str, pcm_48k: np.ndarray, cfg: dict):
    sync_cfg = cfg.get("sync") or {}
    cfg_off = get_sync_offset_ms(cfg, model)
    n_frames = pcm_48k.size // SPF_48K
    pcm_16k = pcm_48k[: n_frames * SPF_48K].reshape(-1, 3).mean(axis=1).astype(np.float32) / 32768.0

    av = create_avatar(model, avatar_id=avatar_id)
    if not getattr(av, "ready", False):
        raise RuntimeError(f"{avatar_id}/{model} chưa ready!")

    ir = getattr(av, "idle_range", None)
    base_idx = int((ir[0] + ir[1]) // 2) if (ir and len(ir) == 2) else 0
    base_idx = max(0, min(len(av.frames) - 1, base_idx))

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
    av.reset_state()
    chunks = av.extract_audio_chunks(pcm_16k, n_frames, offset_ms=-cfg_off)

    bs = max(1, int(av.batch_size))
    preds = []
    for s in range(0, n_frames, bs):
        e = min(n_frames, s + bs)
        cnt = e - s
        chk = [chunks[i] for i in range(s, e)]
        if cnt < bs:
            chk = chk + [chk[-1]] * (bs - cnt)
        preds.extend(av.infer_batch_preds([base_idx] * bs, chk)[:cnt])

    h, w = av.frames[base_idx].shape[:2]
    y1, y2, x1, x2 = av.get_face_yxyx(base_idx, (h, w))
    fh, fw = y2 - y1, x2 - x1
    y1m = max(0, min(h - 1, y1 + int(fh * 0.48)))
    ref_gray = cv2.cvtColor(av.frames[base_idx][y1m:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)

    best_k, best_diff = 0, -1.0
    for k in range(n_frames):
        if alphas[k] < 0.85:
            continue
        fr = av.compose_frame(base_idx, preds[k], float(alphas[k]))
        g = cv2.cvtColor(fr[y1m:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = float(np.mean(np.abs(g - ref_gray)))
        if d > best_diff:
            best_diff, best_k = d, k

    pred_face = preds[best_k]
    orig_full = av.frames[base_idx].copy()
    final_full = av.compose_frame(base_idx, pred_face, 1.0)

    # Raw model warped into face box (BEFORE mask & BEFORE enhance)
    raw_up = av._pred_to_box(pred_face, base_idx, (y1, y2, x1, x2))
    raw_full = orig_full.copy()
    raw_full[y1:y2, x1:x2] = raw_up

    # Build full-size mask overlay on top of raw model face
    use_fp = getattr(av, "use_mouth_face_parsing", True)
    ry0, ry1, rx0, rx1, mask_u8, _ = av._blend_region(base_idx, fw, fh, use_face_parse=use_fp)
    full_mask = np.zeros((fh, fw), dtype=np.uint8)
    if mask_u8 is not None:
        full_mask[ry0:ry1, rx0:rx1] = mask_u8
    overlay_box = raw_up.copy()
    m_f = (full_mask.astype(np.float32) / 255.0)[..., None] * 0.35
    tint = np.zeros_like(overlay_box)
    tint[:, :, 1] = 255
    overlay_box = np.clip(overlay_box.astype(np.float32) * (1.0 - m_f) + tint.astype(np.float32) * m_f, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours((full_mask >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_box, cnts, -1, (0, 255, 255), 2)
    mask_full = orig_full.copy()
    mask_full[y1:y2, x1:x2] = overlay_box

    cy1 = max(0, y1 - int(fh * 0.05))
    cy2 = min(h, y2 + int(fh * 0.08))
    cx1 = max(0, x1 - int(fw * 0.05))
    cx2 = min(w, x2 + int(fw * 0.05))

    c_orig = orig_full[cy1:cy2, cx1:cx2]
    c_raw = raw_full[cy1:cy2, cx1:cx2]
    c_mask = mask_full[cy1:cy2, cx1:cx2]
    c_final = final_full[cy1:cy2, cx1:cx2]

    sub_dir = os.path.join(OUT_ROOT, f"{avatar_id}_{model}")
    os.makedirs(sub_dir, exist_ok=True)
    cv2.imwrite(os.path.join(sub_dir, "01_orig.png"), c_orig)
    cv2.imwrite(os.path.join(sub_dir, "02_raw_model.png"), c_raw)
    cv2.imwrite(os.path.join(sub_dir, "03_mask_overlay.png"), c_mask)
    cv2.imwrite(os.path.join(sub_dir, "04_final_blended.png"), c_final)

    print(
        f"  {avatar_id:10s} / {model:10s}: peak_k={best_k:2d} diff={best_diff:.2f} "
        f"enhancer={av.face_enhancer.backend} tight={av.tight_mask} raw_shape={pred_face.shape[:2]} -> {sub_dir}/"
    )
    del av, preds
    gc.collect()
    release_vram()
    return c_orig, c_raw, c_final


def save_compare_3x3(rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], out_path: str):
    """Lưu bảng 3 hàng (Wav2Lip | Ultralight | MuseTalk) × 3 cột (01_orig | 02_raw_model_out | 03_final_blended)."""
    if not rows:
        return
    tile_h, tile_w = 240, 220
    header_h = 34
    label_w = 135
    canvas_h = header_h + len(rows) * tile_h
    canvas_w = label_w + 3 * tile_w
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
    col_titles = ("01_orig", "02_raw_model_out", "03_final_blended")
    for ci, title in enumerate(col_titles):
        cx = label_w + ci * tile_w
        cv2.putText(canvas, title, (cx + 12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    for ri, (name, im1, im2, im3) in enumerate(rows):
        ry = header_h + ri * tile_h
        cv2.putText(canvas, name, (12, ry + tile_h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 220, 255), 2, cv2.LINE_AA)
        for ci, im in enumerate((im1, im2, im3)):
            tile = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            cx = label_w + ci * tile_w
            canvas[ry:ry + tile_h, cx:cx + tile_w] = tile
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Đã lưu bảng 3×3: {out_path}")


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    print_weights_summary()
    if "--rebuild" in sys.argv:
        rebuild_all_mouth_geom()
    cfg = load_cfg()
    pcm_48k = np.load(AUDIO_CACHE).astype(np.int16)
    print(f"\n=== XUẤT 4 ẢNH KIỂM CHỨNG (VERSION={VERSION}) ===")
    chinh_tiles = []
    chinh_rows = []
    for aid, model in TARGETS:
        c_orig, c_raw, c_final = export_one(aid, model, pcm_48k, cfg)
        if aid == "chinh":
            if not chinh_tiles:
                chinh_tiles.append(("Original", c_orig))
            chinh_tiles.append((f"{model} v{VERSION}", c_final))
            chinh_rows.append((model, c_orig, c_raw, c_final))
    # Lưu ảnh so sánh ngang cho chinh
    target_h = 320
    rendered_tiles = []
    for label, img in chinh_tiles:
        hh, ww = img.shape[:2]
        tw = max(1, int(round(ww * (target_h / float(max(1, hh))))))
        tile = cv2.resize(img, (tw, target_h), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(tile, (0, 0), (tw, 30), (20, 20, 20), -1)
        cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        rendered_tiles.append(tile)
    out_cmp = os.path.join(OUT_ROOT, "mouth_compare_chinh.jpg")
    cv2.imwrite(out_cmp, np.concatenate(rendered_tiles, axis=1), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"\nĐã cập nhật ảnh so sánh: {out_cmp}")

    # Lưu bảng 3×3 compare_3models.jpg và copy 03_mask_overlay.png ra debug_lip/
    save_compare_3x3(chinh_rows, os.path.join(OUT_ROOT, "compare_3models.jpg"))
    for src_sub, dst_name in (
        ("chinh_musetalk/03_mask_overlay.png", "03_mask_overlay.png"),
        ("chinh_wav2lip/03_mask_overlay.png", "03_mask_overlay_wav2lip.png"),
    ):
        sp = os.path.join(OUT_ROOT, src_sub)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(OUT_ROOT, dst_name))


if __name__ == "__main__":
    main()
