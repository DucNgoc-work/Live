"""
Script bóc tách hàng loạt (Batch Processing) cho TẤT CẢ nhân vật trong data/avatars/:
  1. Bóc tách khung hình chuẩn 25 FPS + landmark miệng-cằm chuẩn Ultralight (frames/, face_imgs/, coords.json, coords.pkl).
  2. Dùng FFmpeg tách đoạn giọng thật sạch 5-9.5s (mono, 24kHz PCM WAV, lọc tạp âm & chuẩn hóa âm lượng) -> ref.wav + ref_text.txt.
  3. Cập nhật tự động database (data/admin.db -> model='ultralight', img_size=168) và data/avatar_voices.json để Web UI & Backend tự động gắn đúng giọng thật + khẩu hình cho từng nhân vật.

Cách chạy trên Windows (PowerShell):
  .\\venv\\Scripts\\python.exe scripts\\batch_prepare_avatars.py --fps 25 --img_size 168 --sample_rate 24000
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avatars.ultralight.core import find_weight as find_ultralight_weight
from avatars.ultralight.genavatar import generate_avatar as generate_ultralight_avatar
from server.admin_db import upsert_avatar
from utils.audio import extract_ref_wav_from_video


def _probe_video_fps(video_path: Path) -> tuple[str, str, int]:
    """Trả về (r_frame_rate, avg_frame_rate, nb_frames) từ ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not video_path.is_file():
        return "?", "?", 0
    try:
        pr = subprocess.run(
            [
                ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate,avg_frame_rate,nb_frames",
                "-of", "json", str(video_path),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
        if pr.returncode == 0 and pr.stdout.strip():
            streams = (json.loads(pr.stdout) or {}).get("streams") or []
            if streams:
                s = streams[0]
                return str(s.get("r_frame_rate") or "?"), str(s.get("avg_frame_rate") or "?"), int(s.get("nb_frames") or 0)
    except Exception:
        pass
    return "?", "?", 0


def _ensure_video_cfr_25(video_path: Path, target_fps: int = 25) -> tuple[bool, str]:
    """Chuẩn hóa video nguồn source.mp4 về đúng 25fps CFR (dùng -fps_mode cfr cho FFmpeg 8.x)."""
    rfps, afps, nb = _probe_video_fps(video_path)
    want = f"{int(target_fps)}/1"
    if rfps == want and afps == want:
        return False, f"{rfps} (ok, {nb}f)"
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, f"{rfps}/{afps} (no ffmpeg)"
    tmp_out = video_path.parent / "source_cfr25_tmp.mp4"
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-r", str(int(target_fps)),
        "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "24000", "-ac", "1", "-b:a", "128k",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size <= 4096:
        if tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
        return False, f"ERR converting {rfps}->{want}: {proc.stderr.strip()}"
    os.replace(str(tmp_out), str(video_path))
    rfps2, afps2, nb2 = _probe_video_fps(video_path)
    return True, f"{rfps}->{rfps2} CFR ({nb2}f)"


def _validate_ref_voice(wav_path: Path) -> tuple[bool, str]:
    if not wav_path.is_file() or wav_path.stat().st_size <= 1024:
        return False, "missing"
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr, ch, sw, nf = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        dur = nf / float(sr) if sr else 0.0
        if sr == 24000 and ch == 1 and sw == 2 and 5.0 <= dur <= 12.0:
            return True, f"24kHz/1ch/{dur:.1f}s"
        return False, f"{sr}Hz/{ch}ch/{dur:.1f}s"
    except Exception as exc:
        return False, f"err:{exc}"


def _build_idle_indices(avatar_dir: Path, count: int = 45) -> int:
    """Lọc đoạn khung hình gốc sắc nét (ngậm miệng tự nhiên nhất) -> lưu idle_indices.json."""
    frames_dir = avatar_dir / "frames"
    coords_path = avatar_dir / "coords.json"
    img_paths = sorted(frames_dir.glob("*.jpg"))
    if not img_paths:
        return 0
    coords = []
    if coords_path.is_file():
        try:
            coords = json.loads(coords_path.read_text(encoding="utf-8"))
        except Exception:
            coords = []

    scores: list[float] = []
    for i, p in enumerate(img_paths):
        fr = cv2.imread(str(p))
        if fr is None:
            scores.append(1e6)
            continue
        H, W = fr.shape[:2]
        if i < len(coords) and isinstance(coords[i], list) and len(coords[i]) == 4:
            x, y, w, h = [int(v) for v in coords[i]]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
        else:
            y1, y2, x1, x2 = int(H * 0.15), int(H * 0.78), int(W * 0.25), int(W * 0.75)
        fh, fw = max(1, y2 - y1), max(1, x2 - x1)
        my1 = y1 + int(round(fh * 0.66))
        my2 = y1 + int(round(fh * 0.86))
        mx1 = x1 + int(round(fw * 0.32))
        mx2 = x1 + int(round(fw * 0.68))
        roi = fr[my1:my2, mx1:mx2]
        if roi.size < 16:
            scores.append(1e6)
            continue
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_ch = lab[:, :, 0].astype(np.float32)
        dark_ratio = float(np.mean(l_ch < 55.0))
        gy = float(np.mean(np.abs(np.diff(l_ch, axis=0)))) if l_ch.shape[0] > 1 else 0.0
        ab = np.abs(lab[:, :, 1].astype(np.float32) - 128.0) + np.abs(lab[:, :, 2].astype(np.float32) - 128.0)
        teeth_ratio = float(np.mean((l_ch > 180.0) & (ab < 18.0)))
        scores.append(dark_ratio * 100.0 + teeth_ratio * 60.0 + gy * 0.25)

    n_total = len(img_paths)
    win_len = max(1, min(int(count), n_total))
    best_start, best_avg = 0, float("inf")
    for s in range(0, n_total - win_len + 1):
        avg = sum(scores[s : s + win_len]) / float(win_len)
        if avg < best_avg:
            best_avg = avg
            best_start = s
    if best_avg >= 1e5:
        indices = sorted(range(n_total), key=lambda k: scores[k])[: max(1, min(16, n_total))]
    else:
        indices = list(range(best_start, best_start + win_len))
    (avatar_dir / "idle_indices.json").write_text(json.dumps(indices), encoding="utf-8")
    return len(indices)


def _extract_clean_voice_ffmpeg(
    video_path: Path,
    out_wav: Path,
    sample_rate: int = 24000,
    max_sec: float = 9.5,
) -> tuple[bool, str]:
    """Tách đoạn giọng nói sạch (5-9.5s, mono WAV) bằng FFmpeg; tự fallback sang ref.wav sẵn có hoặc PyAV."""
    ffmpeg_bin = shutil.which("ffmpeg")
    sources = [video_path]
    fallback_ref = video_path.parent / "ref.wav"
    if fallback_ref.is_file() and fallback_ref.stat().st_size > 1024:
        sources.append(fallback_ref)

    for src in sources:
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v", "error",
                "-i", str(src),
                "-vn",
                "-t", f"{float(max_sec):.2f}",
                "-af", "highpass=f=80,lowpass=f=11000,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ac", "1",
                "-ar", str(int(sample_rate)),
                "-c:a", "pcm_s16le",
                str(out_wav),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1024:
                    tag = "ffmpeg" if src == video_path else "ffmpeg:ref.wav"
                    return True, tag
            except Exception:
                pass

        # Dự phòng bằng PyAV nếu không có ffmpeg trên PATH
        ok = extract_ref_wav_from_video(
            str(src),
            str(out_wav),
            sample_rate=int(sample_rate),
            max_sec=float(max_sec),
        )
        if ok:
            tag = "pyav" if src == video_path else "pyav:ref.wav"
            return True, tag

    return False, "failed"


def _ensure_ref_text(avatar_dir: Path) -> Path:
    """Đảm bảo có file ref_text.txt (giữ nguyên nếu đã điền, hoặc kế thừa từ ref_voice.txt / ref.txt)."""
    ref_text_path = avatar_dir / "ref_text.txt"
    if ref_text_path.is_file() and ref_text_path.read_text(encoding="utf-8").strip():
        return ref_text_path

    for alt in ("ref_voice.txt", "ref.txt"):
        p = avatar_dir / alt
        if p.is_file():
            content = p.read_text(encoding="utf-8").strip()
            if content:
                ref_text_path.write_text(content + "\n", encoding="utf-8")
                return ref_text_path

    ref_text_path.write_text("", encoding="utf-8")
    return ref_text_path


def _update_avatar_voices_json(voices_map: dict, avatar_id: str, ref_wav_rel: str, ref_txt_rel: str):
    entry = voices_map.get(avatar_id)
    if not isinstance(entry, dict):
        entry = {
            "vi": "vi-VN-HoaiMyNeural",
            "en": "en-US-JennyNeural",
            "zh": "zh-CN-XiaoxiaoNeural",
        }
    entry["model"] = "ultralight"
    entry["ref_voice"] = ref_wav_rel
    entry["ref_text_file"] = ref_txt_rel
    voices_map[avatar_id] = entry


def main():
    parser = argparse.ArgumentParser(
        description="Bóc tách hàng loạt dữ liệu Ultralight (25fps + landmark) và giọng thật (ref.wav) cho toàn bộ nhân vật"
    )
    parser.add_argument("--avatars", nargs="*", default=None, help="Danh sách Avatar ID cụ thể (bỏ trống = xử lý TẤT CẢ)")
    parser.add_argument("--fps", type=int, default=25, help="FPS chuẩn hóa cho khung hình (mặc định 25)")
    parser.add_argument("--img_size", type=int, default=168, help="Kích thước crop khuôn mặt Ultralight (mặc định 168)")
    parser.add_argument("--sample_rate", type=int, default=24000, help="Tần số mẫu file ref.wav (16000 hoặc 24000)")
    parser.add_argument("--voice_sec", type=float, default=9.5, help="Độ dài tối đa đoạn giọng mẫu (5-10 giây)")
    parser.add_argument("--skip_frames", action="store_true", help="Bỏ qua bước tách khung hình/landmark, chỉ tách giọng")
    parser.add_argument("--skip_voice", action="store_true", help="Bỏ qua bước tách giọng, chỉ bóc tách Ultralight")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    avatars_root = PROJECT_ROOT / "data" / "avatars"
    if not avatars_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục {avatars_root}")

    if args.avatars:
        target_ids = [a.strip() for a in args.avatars if a.strip()]
    else:
        target_ids = sorted(
            d.name for d in avatars_root.iterdir()
            if d.is_dir() and (d / "source.mp4").is_file()
        )

    if not target_ids:
        print("Không tìm thấy nhân vật nào có source.mp4 trong data/avatars/.")
        return

    voices_path = PROJECT_ROOT / "data" / "avatar_voices.json"
    voices_map = {}
    if voices_path.is_file():
        try:
            voices_map = json.loads(voices_path.read_text(encoding="utf-8"))
        except Exception:
            voices_map = {}

    print(f"=== BẮT ĐẦU BÓC TÁCH HÀNG LOẠT ({len(target_ids)} nhân vật): {', '.join(target_ids)} ===")
    t_all = time.perf_counter()
    summary = []

    for idx, aid in enumerate(target_ids, start=1):
        t0 = time.perf_counter()
        avatar_dir = avatars_root / aid
        video_path = avatar_dir / "source.mp4"
        if not video_path.is_file():
            print(f"[{idx}/{len(target_ids)}] Bỏ qua '{aid}': thiếu {video_path}")
            continue

        print(f"\n[{idx}/{len(target_ids)}] Đang xử lý nhân vật: {aid}")
        converted, fps_note = _ensure_video_cfr_25(video_path, target_fps=int(args.fps))
        print(f"  - Video source.mp4 FPS: {fps_note}")

        n_frames = 0
        if not args.skip_frames or converted:
            res = generate_ultralight_avatar(
                video_path=str(video_path),
                avatar_id=aid,
                img_size=int(args.img_size),
                target_fps=int(args.fps),
            )
            n_frames = int(res.get("frames", 0))
            upsert_avatar(
                avatar_id=aid,
                name=aid,
                model="ultralight",
                img_size=int(args.img_size),
                description=f"Ultralight {args.fps}fps + Giọng thật ref.wav",
            )
        else:
            n_frames = len(list((avatar_dir / "frames").glob("*.jpg")))
            if (avatar_dir / "coords.pkl").is_file():
                upsert_avatar(
                    avatar_id=aid,
                    name=aid,
                    model="ultralight",
                    img_size=int(args.img_size),
                    description=f"Ultralight {args.fps}fps + Giọng thật ref.wav",
                )

        n_idle = _build_idle_indices(avatar_dir, count=45)
        n_faces = len(list((avatar_dir / "face_imgs").glob("*.jpg")))
        has_pkl = (avatar_dir / "coords.pkl").is_file()
        has_json = (avatar_dir / "coords.json").is_file()
        has_own_ckpt = find_ultralight_weight(avatar_dir.name) is not None

        voice_status = "skipped"
        ref_wav_path = avatar_dir / "ref.wav"
        ok_existing, existing_info = _validate_ref_voice(ref_wav_path)
        if not args.skip_voice:
            if ok_existing:
                voice_status = f"OK ({existing_info})"
            else:
                ok, method = _extract_clean_voice_ffmpeg(
                    video_path=video_path,
                    out_wav=ref_wav_path,
                    sample_rate=int(args.sample_rate),
                    max_sec=float(args.voice_sec),
                )
                _, info2 = _validate_ref_voice(ref_wav_path)
                voice_status = f"OK ({method}, {info2})" if ok else "FAIL"
                if ok and not (avatar_dir / "ref.wav").is_file():
                    shutil.copy2(ref_wav_path, avatar_dir / "ref.wav")

        ref_txt_path = _ensure_ref_text(avatar_dir)
        _update_avatar_voices_json(
            voices_map,
            aid,
            f"data/avatars/{aid}/ref.wav",
            f"data/avatars/{aid}/ref_text.txt",
        )
        rfps_final, _, _ = _probe_video_fps(video_path)
        elapsed = time.perf_counter() - t0
        summary.append((aid, rfps_final, n_frames, n_faces, has_pkl, has_json, n_idle, voice_status, "own" if has_own_ckpt else "shared:tam", elapsed))
        print(
            f"  -> Xong '{aid}' trong {elapsed:.1f}s | fps={rfps_final} | frames={n_frames} | face_imgs={n_faces} | "
            f"pkl={has_pkl} json={has_json} | idle={n_idle} | voice={voice_status}"
        )

    voices_path.write_text(json.dumps(voices_map, ensure_ascii=False, indent=2), encoding="utf-8")
    total_sec = time.perf_counter() - t_all
    print(f"\n=== BẢNG TRẠNG THÁI {len(summary)} NHÂN VẬT ({total_sec:.1f}s) ===")
    print(f"{'Avatar':12s} | {'FPS':6s} | {'Frames':6s} | {'Faces':5s} | {'PKL':5s} | {'JSON':5s} | {'Idle':4s} | {'CKPT':10s} | {'RefVoice':24s}")
    print("-" * 102)
    for aid, fps_s, nf, nfa, hp, hj, ni, vs, ck, el in summary:
        print(f"{aid:12s} | {fps_s:6s} | {nf:6d} | {nfa:5d} | {str(hp):5s} | {str(hj):5s} | {ni:4d} | {ck:10s} | {vs}")


if __name__ == "__main__":
    main()
