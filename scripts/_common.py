import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import av  # noqa: E402
import numpy as np  # noqa: E402

MODELS = ("wav2lip", "ultralight", "musetalk")


def list_avatars() -> list[str]:
    return sorted(
        os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join("data", "avatars", "*", "source.mp4"))
    )


def load_audio(path: str, rate: int) -> np.ndarray:
    out = []
    with av.open(path) as c:
        rs = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for f in c.decode(audio=0):
            out += [r.to_ndarray().reshape(-1) for r in rs.resample(f)]
        out += [r.to_ndarray().reshape(-1) for r in rs.resample(None)]
    return np.concatenate(out).astype(np.int16)


def video_fps(path: str) -> float:
    with av.open(path) as c:
        return float(c.streams.video[0].average_rate)


def avatar_audio(avatar_id: str, rate: int) -> np.ndarray:
    folder = os.path.join("data", "avatars", avatar_id)
    ref = os.path.join(folder, "ref.wav")
    return load_audio(ref if os.path.isfile(ref) else os.path.join(folder, "source.mp4"), rate)
