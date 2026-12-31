"""
Chẩn đoán & kiểm tra tổng thể Wav2Lip trên chinh và minhthu (+ bảng tổng hợp 7 nhân vật):
1. Kiểm tra checkpoint models/wav2lip.pth khớp wav2lip.py (96x96) vs wav2lip_v2.py (256x256), ONNX enhancer, SyncNet.
2. Tổng hợp câu mẫu nhiều âm môi ('Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới.') bằng viXTTS in-process.
3. Render .mp4 chuẩn (-crf 18 -preset veryfast -pix_fmt yuv420p, 25fps CFR) ra:
   - debug_wav2lip/chinh_test_sync.mp4
   - debug_wav2lip/minhthu_test_sync.mp4
4. Xuất ảnh lưới 3 cột tại 5 mốc âm môi (b, p, m, o, a):
   - debug_wav2lip/chinh_diag.jpg (riêng chinh, 5x3)
   - debug_wav2lip/compare_all_grid.jpg (chinh + minhthu, 10x3)
   - Cột 1: Crop gốc theo coords.json
   - Cột 2: Output thô trực tiếp từ model Wav2Lip (96x96, trước khi resize/paste)
   - Cột 3: Khung hình sau dán mặt nạ & mã hóa H.264 CRF18 (đọc ngược từ test_sync.mp4)
5. Đo chuyển động khung hình liên tiếp (xác nhận chinh KHÔNG bị đóng băng) và in bảng đủ 7 nhân vật.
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

from avatars.wav2lip.models.wav2lip import Wav2Lip as Wav2LipV1
from avatars.wav2lip.models.wav2lip_v2 import Wav2Lip as Wav2LipV2
from avatars.wav2lip_avatar import Wav2LipAvatar
from server.muxed_renderer import render_muxed_mp4_sync
from tts.local_vixtts import ensure_loaded, synthesize_wav_bytes
from utils.audio import decode_bytes_to_pcm16

TEST_TEXT = "Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới."
TEST_AVATARS = ["chinh", "minhthu"]
ALL_AVATARS = ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]
OUT_DIR = ROOT / "debug_wav2lip"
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


def _read_mp4_frames(mp4_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def _wav_ok_info(p: Path) -> tuple[bool, float, float]:
    if not p.is_file():
        return False, 0.0, 0.0
    try:
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            raw = wf.readframes(nf)
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0 if sw == 2 else np.zeros(1, dtype=np.float32)
        rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
        return (sr == 24000 and ch == 1 and sw == 2 and nf > 0 and rms > 0.005), round(nf / float(max(1, sr)), 2), round(rms, 4)
    except Exception:
        return False, 0.0, 0.0


def _make_tile(img: np.ndarray, size: int = 220, label: str = "", color=(0, 255, 255)) -> np.ndarray:
    if img is None or img.size == 0:
        tile = np.zeros((size, size, 3), dtype=np.uint8)
    else:
        interp = cv2.INTER_LANCZOS4 if (img.shape[0] < size or img.shape[1] < size) else cv2.INTER_AREA
        tile = cv2.resize(img, (size, size), interpolation=interp)
    if label:
        cv2.rectangle(tile, (0, 0), (size, 24), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return tile


def check_checkpoint_arch():
    print("=== 1. KIỂM TRA KIẾN TRÚC CHECKPOINT & CÔNG CỤ TRONG models/ ===")
    ckpt_p = ROOT / "models" / "wav2lip.pth"
    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    clean = {k.replace("module.", ""): v for k, v in state.items()}
    print(f"  models/wav2lip.pth: {ckpt_p.stat().st_size / 1048576:.2f} MB, {len(clean)} tensors")

    m1 = Wav2LipV1()
    m1.load_state_dict(clean, strict=True)
    print("  avatars/wav2lip/models/wav2lip.py (96x96 BGR [0,1] -> Sigmoid [0,1]): strict=True PASS")

    m2 = Wav2LipV2()
    try:
        m2.load_state_dict(clean, strict=True)
        print("  avatars/wav2lip/models/wav2lip_v2.py (256x256): strict=True PASS")
    except Exception as e:
        print(f"  avatars/wav2lip/models/wav2lip_v2.py (256x256): MISMATCH -> {str(e)[:110]}")

    sync_ckpts = [p.name for p in (ROOT / "models").rglob("*") if "syncnet" in p.name.lower()]
    gan_ckpts = [p.name for p in (ROOT / "models").rglob("*.pth") if "gan" in p.name.lower()]
    onnx_enh = [p.name for p in (ROOT / "models").rglob("*.onnx") if any(k in p.name.lower() for k in ("gfpgan", "codeformer", "esrgan", "restore"))]
    print(f"  SyncNet checkpoints: {sync_ckpts or 'Không có (dùng đo duration_wav vs duration_mp4)'}")
    print(f"  Wav2Lip GAN checkpoints: {gan_ckpts or 'Không có'}")
    print(f"  ONNX face enhancers: {onnx_enh or 'Không có (dùng local Y-Unsharp Mask trong mặt nạ môi)'}")


def main():
    check_checkpoint_arch()
    print("\n=== 2. NẠP viXTTS IN-PROCESS (CPU) ===")
    ensure_loaded("models/vixtts", str(ROOT / "data" / "avatars" / "minhthu" / "ref_voice.wav"))

    all_grid_rows = []
    diag_stats = {}
    phoneme_tags = ["b/chao", "m/moi", "o/hom", "p/pham", "a/ban"]

    for aid in TEST_AVATARS:
        print(f"\n=== TEST AVATAR: {aid} ===")
        ref_wav = str(ROOT / "data" / "avatars" / aid / "ref_voice.wav")
        t_tts0 = time.perf_counter()
        wav_bytes = synthesize_wav_bytes(TEST_TEXT, ref_wav, "vi")
        tts_s = time.perf_counter() - t_tts0
        pcm_48k = decode_bytes_to_pcm16(wav_bytes, target_rate=48000, trim_silence=True)
        wav_s = len(pcm_48k) / 48000.0
        n_frames = max(1, int(round(wav_s * 25.0)))
        pcm_f = pcm_48k.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(pcm_f ** 2))) if pcm_f.size else 0.0
        peak = float(np.max(np.abs(pcm_f))) if pcm_f.size else 0.0
        print(f"  TTS: wav_s={wav_s:.3f}s n_frames={n_frames} rms={rms:.4f} peak={peak:.4f} tts_s={tts_s:.2f}s")

        out_mp4 = OUT_DIR / f"{aid}_test_sync.mp4"
        av = Wav2LipAvatar(avatar_id=aid, fps=25)
        t_r0 = time.perf_counter()
        render_muxed_mp4_sync(av, pcm_48k, str(out_mp4), fps=25, batch_size=4, tail_idle_crossfade=False)
        render_s = time.perf_counter() - t_r0
        mp4_s = _ffprobe_duration(out_mp4)
        delta_s = mp4_s - wav_s

        # Decode H.264 frames từ MP4 để đo chuyển động thật & dựng cột 3
        encoded_frames = _read_mp4_frames(out_mp4)
        motion_diffs = [
            float(np.mean(np.abs(encoded_frames[i].astype(np.float32) - encoded_frames[i - 1].astype(np.float32))))
            for i in range(1, len(encoded_frames))
        ]
        mean_motion = float(np.mean(motion_diffs)) if motion_diffs else 0.0
        max_motion = float(np.max(motion_diffs)) if motion_diffs else 0.0
        print(
            f"  MP4: dur={mp4_s:.3f}s delta_s={delta_s:+.4f}s render_s={render_s:.2f}s "
            f"enc_frames={len(encoded_frames)} motion_mean={mean_motion:.2f} motion_max={max_motion:.2f}"
        )

        # Capture orig & raw 96x96 cùng index chính xác
        av_dbg = Wav2LipAvatar(avatar_id=aid, fps=25)
        av_dbg._in_muxed_sentence = True
        dbg_cap = []
        boxes_used = []
        orig_idx_list = []
        orig_get_box = av_dbg._get_wav2lip_box

        def _wrap_box(idx, shape):
            b = orig_get_box(idx, shape)
            boxes_used.append(b)
            orig_idx_list.append(idx)
            return b

        av_dbg._get_wav2lip_box = _wrap_box
        av_dbg.render_muxed_frames(pcm_48k, n_frames=n_frames, fps=25, offset_frames=0, batch_size=4, debug_capture=dbg_cap)

        pick_fracs = [0.12, 0.32, 0.52, 0.72, 0.90]
        pick_idxs = [min(len(dbg_cap) - 1, max(0, int(round(f * (len(dbg_cap) - 1))))) for f in pick_fracs]
        av_rows = []
        for fi_pos, tag in zip(pick_idxs, phoneme_tags):
            f_i, orig_roi, raw_res, _ = dbg_cap[fi_pos]
            y1, y2, x1, x2 = boxes_used[fi_pos]
            enc_crop = None
            if fi_pos < len(encoded_frames):
                ef = encoded_frames[fi_pos]
                src_h, src_w = av_dbg.frames[orig_idx_list[fi_pos]].shape[:2]
                eh, ew = ef.shape[:2]
                sx, sy = ew / float(src_w), eh / float(src_h)
                ex1, ex2 = max(0, int(round(x1 * sx))), min(ew, int(round(x2 * sx)))
                ey1, ey2 = max(0, int(round(y1 * sy))), min(eh, int(round(y2 * sy)))
                enc_crop = ef[ey1:ey2, ex1:ex2]

            t_s = f_i / 25.0
            c1 = _make_tile(orig_roi, 220, f"{aid} f{f_i} ({t_s:.2f}s) ORIG", (0, 255, 255))
            c2 = _make_tile(raw_res, 220, f"RAW 96x96 ({tag})", (80, 255, 80))
            c3 = _make_tile(enc_crop, 220, "MASK+H264 CRF18", (255, 200, 80))
            row = np.hstack([c1, c2, c3])
            av_rows.append(row)
            all_grid_rows.append(row)

        if aid == "chinh":
            chinh_grid = np.vstack(av_rows)
            cv2.imwrite(str(OUT_DIR / "chinh_diag.jpg"), chinh_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            print(f"  [SAVED] {OUT_DIR / 'chinh_diag.jpg'} ({chinh_grid.shape[1]}x{chinh_grid.shape[0]})")

        diag_stats[aid] = {
            "wav_s": round(wav_s, 3),
            "mp4_s": round(mp4_s, 3),
            "delta_s": round(delta_s, 4),
            "render_s": round(render_s, 2),
            "motion_mean": round(mean_motion, 2),
        }

    comp_grid = np.vstack(all_grid_rows)
    cv2.imwrite(str(OUT_DIR / "compare_all_grid.jpg"), comp_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    print(f"\n[SAVED] {OUT_DIR / 'compare_all_grid.jpg'} ({comp_grid.shape[1]}x{comp_grid.shape[0]})")

    print("\n=== 3. BẢNG TỔNG HỢP ĐỦ 7 NHÂN VẬT ===")
    print("avatar_id | num_frames | full_imgs | img_res | face_bbox_px | coords_rebuilt | ref_wav_ok | wav_s | mp4_s | render_s")
    print("-" * 112)
    for aid in ALL_AVATARS:
        d = ROOT / "data" / "avatars" / aid
        fdir = d / "frames"
        imgs = sorted(list(fdir.glob("*.jpg")) + list(fdir.glob("*.png"))) if fdir.is_dir() else []
        fi_dir = d / "full_imgs"
        fimgs = sorted(list(fi_dir.glob("*.jpg")) + list(fi_dir.glob("*.png"))) if fi_dir.is_dir() else []
        im0 = cv2.imread(str(imgs[0])) if imgs else None
        res_s = f"{im0.shape[1]}x{im0.shape[0]}" if im0 is not None else "0x0"
        coords = json.loads((d / "coords.json").read_text(encoding="utf-8")) if (d / "coords.json").is_file() else []
        avg_bbox = "-"
        if coords:
            arr = np.asarray(coords, dtype=np.float32)
            avg_bbox = f"{arr[:,2].mean():.0f}x{arr[:,3].mean():.0f}"
        rebuilt = (d / "coords.json.bak").is_file()
        ref_ok, ref_dur, _ = _wav_ok_info(d / "ref_voice.wav")
        ds = diag_stats.get(aid)
        ws = f"{ds['wav_s']:.2f}s" if ds else f"{ref_dur:.2f}s(ref)"
        ms = f"{ds['mp4_s']:.2f}s" if ds else "-"
        rs = f"{ds['render_s']:.2f}s" if ds else "-"
        print(f"{aid:10s}| {len(imgs):10d} | {len(fimgs):9d} | {res_s:7s} | {avg_bbox:12s} | {str(rebuilt):14s} | {str(ref_ok):10s} | {ws:10s} | {ms:6s} | {rs}")

    print("\nDIAGNOSE_WAV2LIP_ALL: DONE")


if __name__ == "__main__":
    main()
