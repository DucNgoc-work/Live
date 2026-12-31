"""
Chạy kiểm tra nghiệm thu đầy đủ 7 nhân vật (sau khi rebuild S3FD coords.json + precompute BiSeNet mouth_masks.npz):
- Xóa cache .mp4 cũ (data/muxed_cache/).
- Tổng hợp giọng thật viXTTS in-process cho câu mẫu:
  'Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới.'
- Render .mp4 chuẩn (-crf 18 -preset veryfast -pix_fmt yuv420p, 25fps CFR) cho CẢ 7 nhân vật ra debug_all_avatars/.
- Xuất ảnh lưới 4 cột x 7 hàng: debug_all_avatars/compare_grid.jpg:
  (1) Crop gốc | (2) Output thô Wav2Lip | (3) Dán kiểu cũ (coords.bak + linear paste) | (4) Dán mới (BiSeNet + LANCZOS4 + CIE-LAB + Unsharp + H.264 CRF18)
- In bảng tổng hợp đầy đủ 11 cột.
"""
from __future__ import annotations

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

import cv2
import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from avatars.wav2lip_avatar import Wav2LipAvatar
from server.muxed_renderer import render_muxed_mp4_sync
from tts.local_vixtts import ensure_loaded, synthesize_wav_bytes
from utils.audio import decode_bytes_to_pcm16

TEST_TEXT = "Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới."
ALL_AVATARS = ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]
OUT_DIR = ROOT / "debug_all_avatars"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _ffprobe_duration(mp4_path: Path) -> float:
    ffp = shutil.which("ffprobe")
    if not ffp or not mp4_path.is_file():
        return -1.0
    pr = subprocess.run(
        [ffp, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(mp4_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
    )
    try:
        return float(pr.stdout.strip()) if pr.returncode == 0 and pr.stdout.strip() else -1.0
    except Exception:
        return -1.0


def _wav_ok(p: Path) -> tuple[bool, float]:
    if not p.is_file():
        return False, 0.0
    try:
        with wave.open(str(p), "rb") as wf:
            sr, ch, sw, nf = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        return (sr == 24000 and ch == 1 and sw == 2 and nf > 0), round(nf / float(max(1, sr)), 2)
    except Exception:
        return False, 0.0


def _make_tile(img: np.ndarray, size: int = 210, label: str = "", color=(0, 255, 255)) -> np.ndarray:
    if img is None or img.size == 0:
        tile = np.zeros((size, size, 3), dtype=np.uint8)
    else:
        interp = cv2.INTER_LANCZOS4 if (img.shape[0] < size or img.shape[1] < size) else cv2.INTER_AREA
        tile = cv2.resize(img, (size, size), interpolation=interp)
    if label:
        cv2.rectangle(tile, (0, 0), (size, 22), (0, 0, 0), -1)
        cv2.putText(tile, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return tile


def main():
    # Xóa sạch cache .mp4 cũ
    cache_dir = ROOT / "data" / "muxed_cache"
    if cache_dir.is_dir():
        for p in cache_dir.iterdir():
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass

    print("=== NẠP viXTTS IN-PROCESS (CPU) ===")
    ensure_loaded("models/vixtts", str(ROOT / "data" / "avatars" / "minhthu" / "ref_voice.wav"))

    grid_rows = []
    print("\n=== BENCHMARK ĐỦ 7 NHÂN VẬT ===")
    header = "avatar_id | num_frames | img_res | face_bbox_px | coords_rebuilt | mask_mode | ref_wav_ok | wav_s | mp4_s | render_s | note"
    print(header)
    print("-" * len(header) + "-" * 18)

    for aid in ALL_AVATARS:
        d = ROOT / "data" / "avatars" / aid
        ref_path = d / "ref_voice.wav"
        ref_ok, _ = _wav_ok(ref_path)
        note_parts = []
        if not ref_ok:
            ref_path = ROOT / "data" / "avatars" / "minhthu" / "ref_voice.wav"
            note_parts.append("fallback_ref")

        fi_dir = d / "full_imgs"
        fi_n = len(list(fi_dir.glob("*.*"))) if fi_dir.is_dir() else 0
        if fi_n == 1:
            note_parts.append("full_imgs=1(frames=250)")
        elif aid in ("mai", "thu"):
            note_parts.append("mai==thu_src")

        wav_bytes = synthesize_wav_bytes(TEST_TEXT, str(ref_path), "vi")
        pcm_48k = decode_bytes_to_pcm16(wav_bytes, target_rate=48000, trim_silence=True)
        wav_s = len(pcm_48k) / 48000.0
        n_frames = max(1, int(round(wav_s * 25.0)))

        av = Wav2LipAvatar(avatar_id=aid, fps=25)
        mask_mode = getattr(av, "active_mask_mode", "elliptical_blending")
        out_mp4 = OUT_DIR / f"{aid}_test_sync.mp4"
        t_r0 = time.perf_counter()
        render_muxed_mp4_sync(av, pcm_48k, str(out_mp4), fps=25, batch_size=4, tail_idle_crossfade=False)
        render_s = time.perf_counter() - t_r0
        mp4_s = _ffprobe_duration(out_mp4)

        # Decode 1 khung đại diện (mốc ~52% âm 'o/hom') từ mp4 đã nén
        cap = cv2.VideoCapture(str(out_mp4))
        enc_frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            enc_frames.append(fr)
        cap.release()

        # Capture orig & raw cho cùng lượt render (chỉ lấy khung mid để nhanh)
        av_dbg = Wav2LipAvatar(avatar_id=aid, fps=25)
        av_dbg._in_muxed_sentence = True
        dbg_cap = []
        boxes_used = []
        orig_idxs = []
        orig_get_box = av_dbg._get_wav2lip_box

        def _wrap_box(idx, shape):
            b = orig_get_box(idx, shape)
            boxes_used.append(b)
            orig_idxs.append(idx)
            return b

        av_dbg._get_wav2lip_box = _wrap_box
        av_dbg.render_muxed_frames(pcm_48k, n_frames=n_frames, fps=25, offset_frames=0, batch_size=4, debug_capture=dbg_cap)

        pick_i = min(len(dbg_cap) - 1, max(0, int(round(0.52 * (len(dbg_cap) - 1)))))
        f_i, orig_roi, raw_res, _ = dbg_cap[pick_i]
        y1, y2, x1, x2 = boxes_used[pick_i]

        # Cột 3: mô phỏng dán kiểu cũ (coords.json.bak nếu có + INTER_LINEAR, không BiSeNet/CIE-LAB/Unsharp)
        old_crop = orig_roi.copy()
        try:
            bak_p = d / "coords.json.bak"
            if bak_p.is_file():
                bak_c = json.loads(bak_p.read_text(encoding="utf-8"))
                ax, ay, aw, ah = [int(v) for v in bak_c[orig_idxs[pick_i] % len(bak_c)]]
                src_fr = av_dbg.frames[orig_idxs[pick_i]]
                sh, sw = src_fr.shape[:2]
                ox1, oy1 = max(0, ax), max(0, ay)
                ox2, oy2 = min(sw, ax + aw), min(sh, ay + ah)
                if oy2 - oy1 > 20 and ox2 - ox1 > 20:
                    old_paste = src_fr.copy()
                    # Cắt từ raw_res rồi dán cứng INTER_LINEAR (không mặt nạ mềm, không CIE-LAB, không Unsharp)
                    old_paste[oy1:oy2, ox1:ox2] = cv2.resize(raw_res, (ox2 - ox1, oy2 - oy1), interpolation=cv2.INTER_LINEAR)
                    old_crop = old_paste[y1:y2, x1:x2]
        except Exception:
            pass

        # Cột 4: dán mới sau H.264 CRF18 (đọc từ out_mp4)
        new_crop = None
        if pick_i < len(enc_frames):
            ef = enc_frames[pick_i]
            src_h, src_w = av_dbg.frames[orig_idxs[pick_i]].shape[:2]
            eh, ew = ef.shape[:2]
            sx, sy = ew / float(src_w), eh / float(src_h)
            ex1, ex2 = max(0, int(round(x1 * sx))), min(ew, int(round(x2 * sx)))
            ey1, ey2 = max(0, int(round(y1 * sy))), min(eh, int(round(y2 * sy)))
            new_crop = ef[ey1:ey2, ex1:ex2]

        c1 = _make_tile(orig_roi, 210, f"{aid} f{f_i} ORIG", (0, 255, 255))
        c2 = _make_tile(raw_res, 210, "RAW 96x96", (80, 255, 80))
        c3 = _make_tile(old_crop, 210, "OLD LINEAR+BAK", (120, 180, 255))
        c4 = _make_tile(new_crop, 210, "NEW BISENET+CRF18", (255, 210, 60))
        grid_rows.append(np.hstack([c1, c2, c3, c4]))

        coords = json.loads((d / "coords.json").read_text(encoding="utf-8"))
        arr = np.asarray(coords, dtype=np.float32)
        avg_bbox = f"{arr[:,2].mean():.0f}x{arr[:,3].mean():.0f}"
        sh0, sw0 = av.frames[0].shape[:2]
        rebuilt = (d / "coords.json.bak").is_file()
        note = ",".join(note_parts) or "ok"
        print(
            f"{aid:10s}| {len(av.frames):10d} | {sw0}x{sh0:4d} | {avg_bbox:12s} | {str(rebuilt):14s} | "
            f"{mask_mode:24s} | {str(ref_ok):10s} | {wav_s:5.2f}s | {mp4_s:5.2f}s | {render_s:6.2f}s | {note}"
        )

    grid = np.vstack(grid_rows)
    grid_p = OUT_DIR / "compare_grid.jpg"
    cv2.imwrite(str(grid_p), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"\n[SAVED] {grid_p} ({grid.shape[1]}x{grid.shape[0]})")
    print("BENCHMARK_ALL_7_DONE")


if __name__ == "__main__":
    main()
