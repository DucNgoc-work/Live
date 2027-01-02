"""
Kiểm tra nghiệm thu: dựng thật câu mẫu cho từng nhân vật với từng model đang sẵn sàng, qua đúng đường chạy của server.

  python scripts/benchmark_all_7_avatars.py                                  # mọi nhân vật đủ dữ liệu, cả 3 model
  python scripts/benchmark_all_7_avatars.py --avatar_id chinh mai --models musetalk
  python scripts/benchmark_all_7_avatars.py --models ultralight --out debug_ultralight_all7   # Crop gốc | Raw | Sau ghép
  python scripts/benchmark_all_7_avatars.py --report                         # chỉ ghép ảnh và in bảng từ các lần chạy trước

Ghi vào debug_gpu/: <nhân vật>_<model>.mp4, crops/*.png, results.json, compare_models_gpu.jpg. Không đụng tới cache của server.
Ảnh so sánh lấy cùng một khung hình ở cả ba model, cắt sau khi đã hậu xử lý, trước khi nén.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from utils.device import configure_runtime, video_encoder_args, vram_usage

TEST_TEXT = "Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới."
ALL_IDS = ("chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "thu")
MODELS = ("wav2lip", "ultralight", "musetalk")
LABELS = {"wav2lip": "Wav2Lip", "ultralight": "Ultralight", "musetalk": "MuseTalk"}
OUT = ROOT / "debug_gpu"
RESULTS = OUT / "results.json"


class PeakVram:
    """Đỉnh VRAM của cả card trong lúc chạy, lấy mẫu mỗi 50 ms (tính cả phần của ONNX Runtime)."""

    def __enter__(self):
        self.peak, self._stop = 0.0, threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()
        return self

    def _poll(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, vram_usage()["used_gb"])
            self._stop.wait(0.05)

    def __exit__(self, *_):
        self._stop.set()
        self._t.join()


def inventory(aid: str) -> dict:
    d = ROOT / "data" / "avatars" / aid
    ref = next((d / n for n in ("ref.wav", "ref_voice.wav") if (d / n).is_file()), None)
    count = lambda sub: sum(1 for p in (d / sub).glob("*.*")) if (d / sub).is_dir() else 0
    coords = {}
    for m in MODELS:
        f = d / f"coords_{m}.json"
        coords[m] = len(json.loads(f.read_text(encoding="utf-8"))) if f.is_file() else 0
    return {"frames": count("frames"), "full_imgs": count("full_imgs"), "ref": str(ref) if ref else "", "coords": coords,
            "latents": (d / "musetalk" / "latents.pt").is_file()}


def _crop_box(av, idx: int, shape) -> tuple[int, int, int, int]:
    from avatars.coords import load_coords

    coords, _ = load_coords(av.avatar_dir, "wav2lip")
    x, y, w, h = coords[idx]
    side = int(1.25 * max(w, h))
    cx, cy = x + w // 2, y + int(0.55 * h)
    y1, x1 = max(0, cy - side // 2), max(0, cx - side // 2)
    return y1, min(shape[0], y1 + side), x1, min(shape[1], x1 + side)


def run(aid: str, model: str, wav: Path, tts_s: float) -> dict:
    from avatars import create_avatar
    from server.muxed_renderer import render_muxed_mp4_sync
    from utils.audio import decode_bytes_to_pcm16

    pcm = decode_bytes_to_pcm16(wav.read_bytes(), target_rate=24000, trim_silence=False)
    n = int(round(pcm.size / 24000 * 25))
    hop = pcm[: pcm.size // 960 * 960].astype(np.float32).reshape(-1, 960)
    loud = int(np.argmax(np.convolve((hop ** 2).mean(axis=1), np.ones(3) / 3, "same")[5:-8])) + 5
    want = {loud} | {int(v) for v in np.linspace(8, n - 10, 6)}

    with PeakVram() as peak:
        t0 = time.perf_counter()
        av = create_avatar(model=model, avatar_id=aid)
        av.warmup()
        load_s = time.perf_counter() - t0
        paste, seen = av._paste, [0]

        def spy(frame, pred, box, idx, scale=1.0):
            f_i = seen[0]
            seen[0] += 1
            if f_i not in want:
                return paste(frame, pred, box, idx, scale)
            y1, y2, x1, x2 = _crop_box(av, idx, frame.shape)
            if f_i == loud:
                cv2.imwrite(str(OUT / "crops" / f"{aid}_goc.png"), frame[y1:y2, x1:x2])
                raw, (by1, by2, bx1, bx2) = frame.copy(), box
                raw[by1:by2, bx1:bx2] = cv2.resize(np.clip(pred, 0, 255).astype(np.uint8), (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_LANCZOS4)
                cv2.imwrite(str(OUT / "crops" / f"{aid}_{model}_raw.png"), raw[y1:y2, x1:x2])
            out = paste(frame, pred, box, idx, scale)
            cv2.imwrite(str(OUT / "crops" / f"{aid}_{model}{'' if f_i == loud else f'_f{f_i:03d}'}.png"), out[y1:y2, x1:x2])
            return out

        av._paste = spy
        mp4 = OUT / f"{aid}_{model}.mp4"
        t0 = time.perf_counter()
        render_muxed_mp4_sync(av, pcm, str(mp4), tail_idle_crossfade=True, is_first_chunk=True, sample_rate=24000)
        render_s = time.perf_counter() - t0
    m = av.last_sync_metrics
    return {
        "avatar": aid, "model": model, "weight_file": m["weight_file"].split("@")[0], "enhancer": m["enhancer_name"],
        "vram_peak_gb": peak.peak, "load_s": round(load_s, 2), "tts_s": round(tts_s, 2), "infer_s": m["inference_s"],
        "enhance_s": m["enhance_s"], "blend_s": m["blend_s"], "mux_s": m["mux_s"], "total_s": round(tts_s + render_s, 2),
        "audio_s": m["wav_total_s"], "mp4_s": m["mp4_s"], "frames": m["video_frames"], "mp4": mp4.relative_to(ROOT).as_posix(),
    }


def compare_sheet(ids: list[str], notes: dict, cols: list[tuple[str, str]], name: str) -> Path:
    side, head = 470, 34
    try:
        font = ImageFont.truetype("arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    sheet = Image.new("RGB", (side * len(cols), (side + head) * len(ids)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for r, aid in enumerate(ids):
        for c, (key, label) in enumerate(cols):
            x, y = c * side, r * (side + head)
            draw.text((x + 8, y + 7), f"{aid} | {label}", font=font, fill=(255, 255, 255))
            p = OUT / "crops" / f"{aid}_{key}.png"
            if p.is_file():
                sheet.paste(Image.open(p).convert("RGB").resize((side, side), Image.LANCZOS), (x, y + head))
            else:
                text = notes.get((aid, key)) or ("Thiếu ultralight.pth" if key.startswith("ultralight") else "Chưa chạy")
                draw.multiline_text((x + 14, y + head + side // 2 - 30), "\n".join(text[i:i + 34] for i in range(0, len(text), 34)), font=font, fill=(255, 190, 90))
    out = OUT / name
    sheet.save(out, quality=93)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Dựng thật câu mẫu với từng model và đo thời gian, VRAM")
    ap.add_argument("--avatar_id", nargs="+", default=list(ALL_IDS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--out", default="", help="Thư mục kết quả, mặc định debug_gpu")
    ap.add_argument("--report", action="store_true", help="Không dựng, chỉ ghép ảnh và in bảng từ results.json")
    args = ap.parse_args()
    global OUT, RESULTS
    if args.out:
        OUT = Path(args.out).resolve()
        RESULTS = OUT / "results.json"

    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    (OUT / "wav").mkdir(exist_ok=True)
    rows = {(r["avatar"], r["model"]): r for r in json.loads(RESULTS.read_text(encoding="utf-8"))} if RESULTS.is_file() else {}
    inv = {aid: inventory(aid) for aid in args.avatar_id}
    usable = [a for a in args.avatar_id if inv[a]["frames"] and inv[a]["ref"] and inv[a]["coords"]["wav2lip"]]
    for a in args.avatar_id:
        if a not in usable:
            print(f"[BỎ QUA] {a}: khung hình={inv[a]['frames']}, tọa độ={inv[a]['coords']['wav2lip']}, giọng mẫu={'có' if inv[a]['ref'] else 'thiếu'}")

    failed = 0
    if not args.report:
        configure_runtime()
        from server.model_weights import get_cpu_model_info
        from tts.local_vixtts import ensure_loaded, synthesize_wav_bytes

        print("VRAM trước khi nạp:", vram_usage(), "| mã hóa video:", " ".join(video_encoder_args()))
        assert ensure_loaded("models/vixtts", inv[usable[0]]["ref"]), "Không nạp được viXTTS"
        synthesize_wav_bytes("Xin chào.", inv[usable[0]]["ref"], "vi")  # lượt đầu còn khởi động CUDA, không tính giờ
        wavs = {}
        for a in usable:
            t0 = time.perf_counter()
            data = synthesize_wav_bytes(TEST_TEXT, inv[a]["ref"], "vi")
            wavs[a] = (OUT / "wav" / f"{a}.wav", time.perf_counter() - t0)
            wavs[a][0].write_bytes(data)
        for model in args.models:
            for a in usable:
                info = get_cpu_model_info(a)[model]
                if not info["available"]:
                    rows[(a, model)] = {"avatar": a, "model": model, "skipped": info["hint"] or info["error"] or info["status"]}
                    continue
                try:
                    rows[(a, model)] = run(a, model, *wavs[a])
                except Exception as exc:
                    failed += 1
                    rows[(a, model)] = {"avatar": a, "model": model, "skipped": f"LỖI: {exc}"}
        RESULTS.write_text(json.dumps(list(rows.values()), ensure_ascii=False, indent=1), encoding="utf-8")

    cols = ("avatar", "model", "weight_file", "enhancer", "vram_peak_gb", "tts_s", "infer_s", "enhance_s", "blend_s", "mux_s", "total_s", "audio_s", "mp4_s")
    print(" | ".join(cols))
    for (a, m), r in sorted(rows.items()):
        print(f"{a} | {m} | bỏ qua: {r['skipped']}" if "skipped" in r else " | ".join(str(r[c]) for c in cols))
    notes = {k: r["skipped"] for k, r in rows.items() if "skipped" in r}
    shown = [a for a in ALL_IDS if any(k[0] == a for k in rows)] or usable
    if len(args.models) == 1:
        m = args.models[0]
        sheet = ([("goc", "Crop gốc"), (f"{m}_raw", f"Raw {LABELS[m]}"), (m, "Sau ghép")], f"compare_{m}.jpg")
    else:
        sheet = ([("goc", "Crop gốc")] + [(m, LABELS[m]) for m in MODELS], "compare_models_gpu.jpg")
    print("Ảnh so sánh:", compare_sheet(shown, notes, *sheet))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
