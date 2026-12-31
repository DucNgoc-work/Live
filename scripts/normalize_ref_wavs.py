"""Chuẩn hóa giọng mẫu data/avatars/<id>/ref.wav: 24kHz, mono, PCM 16-bit, cắt khoảng lặng thừa đầu/cuối.

  python scripts/normalize_ref_wavs.py            # mọi nhân vật
  python scripts/normalize_ref_wavs.py --check    # chỉ báo cáo
Bản gốc được giữ ở ref.wav.bak (không ghi đè nếu đã có). Nhân vật chưa có giọng mẫu chỉ được báo thiếu.
"""
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from utils.ref_voice import find_ref_wav

SR = 24000
KEEP_HEAD, KEEP_TAIL, TOO_LONG = 0.15, 0.25, 0.35
THRESHOLD_DB = -42.0


def _read(path: Path) -> tuple[np.ndarray, tuple[int, int, int]]:
    with wave.open(str(path), "rb") as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        raw = w.readframes(w.getnframes())
    if fmt != (SR, 1, 2):
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
            capture_output=True, timeout=60,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "ffmpeg không trả dữ liệu")
        raw = proc.stdout
    return np.frombuffer(raw, dtype=np.int16), fmt


def _stats(x: np.ndarray) -> tuple[float, float, float, float]:
    """(RMS dB, nền dB, lặng đầu s, lặng cuối s)"""
    k = SR // 50
    f = x[: len(x) // k * k].reshape(-1, k).astype(np.float64) / 32768.0
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-6)
    on = np.where(db > THRESHOLD_DB)[0]
    if on.size == 0:
        raise ValueError("file gần như im lặng")
    rms = 20 * np.log10(np.sqrt((f ** 2).mean()) + 1e-6)
    return rms, float(np.percentile(db, 5)), on[0] * 0.02, (len(db) - 1 - on[-1]) * 0.02


def main() -> int:
    check, bad = "--check" in sys.argv, 0
    for d in sorted(p for p in (ROOT / "data" / "avatars").iterdir() if p.is_dir() and not p.name.startswith(".")):
        rel = find_ref_wav(d.name)
        if not rel:
            print(f"{d.name:11s} THIẾU ref.wav")
            bad += 1
            continue
        try:
            src, dst = ROOT / rel, d / "ref.wav"
            x, fmt = _read(src)
            rms, floor, head, tail = _stats(x)
            line = f"{d.name:11s} {fmt[0]}Hz {fmt[1]}ch {fmt[2] * 8}bit {len(x) / SR:.2f}s RMS {rms:.1f}dB nền {floor:.1f}dB lặng {head:.2f}/{tail:.2f}s"
            a = int(max(0.0, head - KEEP_HEAD) * SR) if head > TOO_LONG else 0
            b = len(x) - (int(max(0.0, tail - KEEP_TAIL) * SR) if tail > TOO_LONG else 0)
            if fmt == (SR, 1, 2) and a == 0 and b == len(x) and src.name == "ref.wav":
                print(line, "| đã chuẩn")
                continue
            if not check:
                bak = d / "ref.wav.bak"
                if dst.is_file() and not bak.is_file():
                    shutil.copy2(dst, bak)
                tmp = d / "ref_tmp.wav"
                with wave.open(str(tmp), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR)
                    w.writeframes(x[a:b].tobytes())
                os.replace(tmp, dst)
            print(line, f"| {'cần cắt' if check else 'đã cắt'} còn {(b - a) / SR:.2f}s")
        except Exception as exc:
            bad += 1
            print(f"{d.name:11s} LỖI: {exc}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
