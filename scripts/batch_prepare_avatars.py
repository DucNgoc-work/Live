"""
Script bóc tách hàng loạt (Batch Processing) cho TẤT CẢ nhân vật trong data/avatars/:
  1. Bóc tách khung hình chuẩn 25 FPS + landmark miệng-cằm chuẩn Ultralight (frames/, face_imgs/, coords.json, coords.pkl).
  2. Dùng FFmpeg tách đoạn giọng thật sạch 5-9.5s (mono, 24kHz PCM WAV, lọc tạp âm & chuẩn hóa âm lượng) -> ref_voice.wav + ref_text.txt.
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
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avatars.ultralight.genavatar import generate_avatar as generate_ultralight_avatar
from server.admin_db import upsert_avatar
from utils.audio import extract_ref_wav_from_video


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
        description="Bóc tách hàng loạt dữ liệu Ultralight (25fps + landmark) và giọng thật (ref_voice.wav) cho toàn bộ nhân vật"
    )
    parser.add_argument("--avatars", nargs="*", default=None, help="Danh sách Avatar ID cụ thể (bỏ trống = xử lý TẤT CẢ)")
    parser.add_argument("--fps", type=int, default=25, help="FPS chuẩn hóa cho khung hình (mặc định 25)")
    parser.add_argument("--img_size", type=int, default=168, help="Kích thước crop khuôn mặt Ultralight (mặc định 168)")
    parser.add_argument("--sample_rate", type=int, default=24000, help="Tần số mẫu file ref_voice.wav (16000 hoặc 24000)")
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
        n_frames = 0
        if not args.skip_frames:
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
                description=f"Ultralight {args.fps}fps + Giọng thật ref_voice.wav",
            )
        elif (avatar_dir / "coords.pkl").is_file():
            upsert_avatar(
                avatar_id=aid,
                name=aid,
                model="ultralight",
                img_size=int(args.img_size),
                description=f"Ultralight {args.fps}fps + Giọng thật ref_voice.wav",
            )

        voice_status = "skipped"
        ref_wav_path = avatar_dir / "ref_voice.wav"
        if not args.skip_voice:
            ok, method = _extract_clean_voice_ffmpeg(
                video_path=video_path,
                out_wav=ref_wav_path,
                sample_rate=int(args.sample_rate),
                max_sec=float(args.voice_sec),
            )
            voice_status = f"OK ({method}, {ref_wav_path.stat().st_size // 1024} KB)" if ok else "FAIL"
            if ok and not (avatar_dir / "ref.wav").is_file():
                shutil.copy2(ref_wav_path, avatar_dir / "ref.wav")

        ref_txt_path = _ensure_ref_text(avatar_dir)
        _update_avatar_voices_json(
            voices_map,
            aid,
            f"data/avatars/{aid}/ref_voice.wav",
            f"data/avatars/{aid}/ref_text.txt",
        )
        elapsed = time.perf_counter() - t0
        summary.append((aid, n_frames, voice_status, ref_txt_path.name, elapsed))
        print(
            f"  -> Xong '{aid}' trong {elapsed:.1f}s | frames={n_frames} ({args.fps}fps) | "
            f"voice={voice_status} | text={ref_txt_path.name}"
        )

    voices_path.write_text(json.dumps(voices_map, ensure_ascii=False, indent=2), encoding="utf-8")
    total_sec = time.perf_counter() - t_all
    print(f"\n=== HOÀN TẤT BÓC TÁCH {len(summary)} NHÂN VẬT TRONG {total_sec:.1f}s ===")
    for aid, nf, vs, tn, el in summary:
        print(f"  - {aid:12s} | model=ultralight | frames={nf:4d} | ref_voice={vs} | {tn} | {el:.1f}s")


if __name__ == "__main__":
    main()
