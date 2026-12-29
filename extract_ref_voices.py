"""Tự động tách giọng gốc sạch (ref.wav, mono, 24kHz, 6-15s) bằng FFmpeg cho từng nhân vật
và cập nhật data/avatar_voices.json để mặc định clone giọng từ chính ref.wav.

Chạy:
  venv\\Scripts\\python.exe extract_ref_voices.py --force
  venv\\Scripts\\python.exe extract_ref_voices.py --avatar chinh --sr 24000
"""
import argparse
import json
import os
import wave

import numpy as np

from utils.audio import extract_ref_wav_from_video

AVATARS_DIR = os.path.join("data", "avatars")
VOICES_JSON = os.path.join("data", "avatar_voices.json")

MALE_IDS = {"chinh", "cong"}


def inspect_wav(path: str) -> dict:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        nf = wf.getnframes()
        raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float32) / 32768.0
    return {
        "sr": sr,
        "ch": ch,
        "dur": nf / float(sr) if sr > 0 else 0.0,
        "rms": float(np.sqrt(np.mean(raw ** 2))) if raw.size else 0.0,
        "peak": float(np.max(np.abs(raw))) if raw.size else 0.0,
    }


def _default_fallbacks(avatar_id: str, existing: dict) -> dict:
    is_male = avatar_id.lower() in MALE_IDS
    return {
        "fallback_vi": existing.get("fallback_vi") or (
            existing.get("vi") if existing.get("vi") and "Neural" in str(existing.get("vi")) else (
                "vi-VN-NamMinhNeural" if is_male else "vi-VN-HoaiMyNeural"
            )
        ),
        "fallback_en": existing.get("fallback_en") or (
            existing.get("en") if existing.get("en") and "Neural" in str(existing.get("en")) else (
                "en-US-GuyNeural" if is_male else "en-US-JennyNeural"
            )
        ),
        "fallback_zh": existing.get("fallback_zh") or (
            existing.get("zh") if existing.get("zh") and "Neural" in str(existing.get("zh")) else (
                "zh-CN-YunxiNeural" if is_male else "zh-CN-XiaoxiaoNeural"
            )
        ),
    }


def update_voice_entry(avatar_id: str, ref_wav_rel: str | None = None):
    data = {}
    if os.path.isfile(VOICES_JSON):
        try:
            with open(VOICES_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
    existing = data.get(avatar_id, {}) if isinstance(data.get(avatar_id), dict) else {}
    fbs = _default_fallbacks(avatar_id, existing)
    if ref_wav_rel:
        ref_norm = ref_wav_rel.replace("\\", "/")
        data[avatar_id] = {
            "engine": "xtts",
            "ref_wav": ref_norm,
            "vi": ref_norm,
            "en": ref_norm,
            "zh": ref_norm,
            **fbs,
        }
    else:
        data[avatar_id] = {
            "engine": "edge",
            "vi": fbs["fallback_vi"],
            "en": fbs["fallback_en"],
            "zh": fbs["fallback_zh"],
            **fbs,
        }
    os.makedirs(os.path.dirname(VOICES_JSON) or ".", exist_ok=True)
    with open(VOICES_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data[avatar_id]


def main():
    ap = argparse.ArgumentParser(description="Tách ref.wav sạch bằng FFmpeg và cập nhật avatar_voices.json")
    ap.add_argument("--avatar", default="", help="Chỉ xử lý 1 nhân vật cụ thể")
    ap.add_argument("--sr", type=int, default=24000, help="Sample rate đầu ra (16000 hoặc 24000)")
    ap.add_argument("--min-sec", type=float, default=6.0)
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--force", action="store_true", help="Tách lại ngay cả khi ref.wav đã tồn tại")
    args = ap.parse_args()

    if not os.path.isdir(AVATARS_DIR):
        print(f"Không tìm thấy {AVATARS_DIR}")
        return

    ids = [args.avatar] if args.avatar else sorted(
        d for d in os.listdir(AVATARS_DIR)
        if os.path.isdir(os.path.join(AVATARS_DIR, d))
    )

    # Giữ lại cấu hình fallback cho các id không có thư mục (ví dụ: cong)
    existing_all = {}
    if os.path.isfile(VOICES_JSON):
        try:
            with open(VOICES_JSON, "r", encoding="utf-8") as f:
                existing_all = json.load(f)
        except Exception:
            existing_all = {}
    for eid in list(existing_all.keys()):
        if not os.path.isdir(os.path.join(AVATARS_DIR, eid)):
            update_voice_entry(eid, None)

    for aid in ids:
        folder = os.path.join(AVATARS_DIR, aid)
        video_path = os.path.join(folder, "source.mp4")
        ref_path = os.path.join(folder, "ref.wav")
        ref_rel = f"data/avatars/{aid}/ref.wav"

        if os.path.isfile(video_path) and (args.force or not os.path.isfile(ref_path)):
            ok = extract_ref_wav_from_video(
                video_path,
                ref_path,
                sample_rate=args.sr,
                min_sec=args.min_sec,
                max_sec=args.max_sec,
            )
            tag = "EXTRACTED" if ok else "EXTRACT_FAILED"
        elif os.path.isfile(ref_path):
            tag = "KEPT"
        else:
            tag = "NO_AUDIO"

        if os.path.isfile(ref_path):
            info = inspect_wav(ref_path)
            update_voice_entry(aid, ref_rel)
            print(
                f"{aid:12s} {tag:14s} sr={info['sr']} ch={info['ch']} "
                f"dur={info['dur']:.2f}s rms={info['rms']:.4f} peak={info['peak']:.3f} -> {ref_rel}"
            )
        else:
            update_voice_entry(aid, None)
            print(f"{aid:12s} {tag:14s} (fallback EdgeTTS)")


if __name__ == "__main__":
    main()
