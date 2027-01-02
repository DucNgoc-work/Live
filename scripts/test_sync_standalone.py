"""
Đo độ khớp môi và độ xiên miệng của từng model bằng chính đường dựng hình của server, rồi chốt lip_offset_frames.

  python scripts/test_sync_standalone.py                                       # mọi nhân vật đủ dữ liệu, 3 model, chỉ đo
  python scripts/test_sync_standalone.py --avatar_id phuongloan --models wav2lip
  python scripts/test_sync_standalone.py --write                               # ghi *_lip_offset_frames vào data/avatar_profiles.json
  python scripts/test_sync_standalone.py --natural                             # độ trễ của người thật trong source.mp4, để đối chiếu

Cách đo (BiSeNet trên từng khung đã ghép):
  lag_frames  tương quan chéo giữa độ to của tiếng và độ há miệng, dương = miệng chậm hơn tiếng. Độ to đo ở dải nguyên âm
              (600-1200 Hz): độ to toàn dải gần như không đi theo độ há miệng vì âm i, u, m, n to mà miệng khép.
              Một câu cho tương quan yếu, nên cộng đường tương quan của mọi nhân vật rồi mới lấy đỉnh cho từng model.
  tilt_err    độ lệch giữa trục hai khóe miệng vẽ ra và trục hai mắt
  closed      độ há miệng trong các khoảng lặng dài hơn 120 ms, theo chiều cao khuôn mặt
Kết quả nằm trong <out>/sync_results.json.
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import re
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

TEST_TEXT = "Xin chào mọi người, hôm nay mình bán bộ mỹ phẩm mới. Cắn một miếng giòn rụm, vị mặn thơm bùng nổ ngay trong miệng."
MODELS = ("wav2lip", "ultralight", "musetalk")
FPS, MAX_LAG = 25, 6


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 24000 and wf.getnchannels() == 1
        return np.frombuffer(wf.readframes(wf.getnframes()), np.int16)


def audio_envelope(pcm: np.ndarray, n: int, sr: int = 24000) -> np.ndarray:
    """RMS trong cửa sổ 40 ms quanh giữa từng khung hình, theo thang dB, 0 = lặng."""
    x = pcm.astype(np.float32) / 32768.0
    hop = sr // FPS
    x = np.pad(x, (0, max(0, n * hop - x.size)))[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-5)
    return np.clip((db + 50.0) / 50.0, 0.0, 1.0)


def vowel_envelope(pcm: np.ndarray, n: int, sr: int = 24000) -> np.ndarray:
    """RMS của dải 600-1200 Hz quanh giữa từng khung hình: lớn khi nguyên âm mở (a, e, o) nên đi theo độ há miệng."""
    from scipy.signal import stft

    f, t, z = stft(pcm.astype(np.float32) / 32768.0, sr, nperseg=960, noverlap=720)
    band = np.sqrt((np.abs(z[(f >= 600) & (f < 1200)]) ** 2).sum(0))
    return np.interp((np.arange(n) + 0.5) / FPS, t, np.convolve(band, np.ones(4) / 4, "same"))


def lag_curve(env: np.ndarray, mouth: np.ndarray) -> np.ndarray:
    return np.array([np.corrcoef(env[max(0, -k): len(env) - max(0, k)], mouth[max(0, k): len(mouth) - max(0, -k)])[0, 1]
                     if mouth.std() > 1e-6 else 0.0 for k in range(-MAX_LAG, MAX_LAG + 1)])


def peak_of(cor: np.ndarray) -> tuple[float, float]:
    """(độ trễ tính bằng khung, hệ số tương quan). Đỉnh được nội suy parabol để thấy lệch dưới 1 khung."""
    i = int(np.argmax(cor))
    frac = 0.0
    if 0 < i < len(cor) - 1:
        den = cor[i - 1] - 2 * cor[i] + cor[i + 1]
        frac = 0.5 * (cor[i - 1] - cor[i + 1]) / den if abs(den) > 1e-9 else 0.0
    return float(i - MAX_LAG + frac), float(cor[i])


def silent_runs(env: np.ndarray, min_frames: int = 4) -> np.ndarray:
    """True ở phần lõi của các khoảng lặng dài hơn 120 ms (bỏ 2 khung chuyển tiếp mỗi đầu)."""
    quiet, out, s = env < 0.22, np.zeros(len(env), bool), None
    for i, q in enumerate(np.append(quiet, False)):
        if q and s is None:
            s = i
        elif not q and s is not None:
            if i - s >= min_frames:
                out[s + 2 : max(s + 3, i - 1)] = True
            s = None
    return out


def measure_frames(frames: list[np.ndarray], coords: list, rolls: list[float]) -> dict[str, np.ndarray]:
    from avatars.face_landmarks import GEO_PARSE, GEO_SIDE, measure_face, parse_faces

    rows = [measure_face(seg, r) for seg, r in zip(parse_faces(frames, coords), rolls)]
    opened = np.array([m["open"] for m in rows]) / GEO_PARSE * GEO_SIDE
    return {"open": np.nan_to_num(opened), "tilt_err": np.array([m["mouth_tilt"] for m in rows]) - np.asarray(rolls)}


def render(av, pcm: np.ndarray, offset: int) -> tuple[list[np.ndarray], list[int]]:
    """Khung đã ghép và chỉ số khung nền tương ứng."""
    import inspect

    n = int(round(pcm.size / 24000 * FPS))
    idxs, step = [], av.next_base_frame

    def spy():
        idx, frame = step()
        idxs.append(idx)
        return idx, frame

    av.next_base_frame = spy
    try:
        av.begin_sentence(n, 0)
        av._in_muxed_sentence = True
        av._ema_box = av._prev_pred = None
        kw = {"offset_frames": offset} if "offset_frames" in inspect.signature(av.render_muxed_frames).parameters else {"offset_samples": offset * 1920}
        res = av.render_muxed_frames(pcm, n_frames=n, fps=FPS, batch_size=max(2, av.muxed_batch_size), sample_rate=24000, **kw)
        enh = getattr(av, "sentence_enhancer", None)
        if hasattr(enh, "flush"):
            enh.flush()
        return (res[0] if isinstance(res, tuple) else res), idxs
    finally:
        del av.next_base_frame
        av.end_sentence()
        av._in_muxed_sentence = False


def asr_match(pcm: np.ndarray, text: str) -> float:
    """% ký tự khớp giữa bản nghe lại của Whisper tiny (có sẵn trên máy) và văn bản gốc."""
    import torch
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

    from utils.audio import to_float16k

    if not hasattr(asr_match, "net"):
        folder = str(ROOT / "models" / "whisper-tiny")
        # models/whisper-tiny chỉ có phần âm thanh, bộ từ vựng đi kèm mã nguồn MuseTalk
        words = WhisperTokenizer(*(str(ROOT / "avatars/musetalk/whisper/whisper/assets/multilingual" / f) for f in ("vocab.json", "merges.txt")))
        proc = WhisperFeatureExtractor.from_pretrained(folder), words
        asr_match.net = WhisperForConditionalGeneration.from_pretrained(folder).eval(), proc
    net, (ears, words) = asr_match.net
    feats = ears(to_float16k(pcm, 24000), sampling_rate=16000, return_tensors="pt").input_features
    with torch.inference_mode():
        ids = net.generate(feats, language="vi", task="transcribe", num_beams=3)
    clean = lambda s: re.sub(r"[^\w ]", "", s.lower()).strip()
    heard = clean(words.decode([int(t) for t in ids[0] if t < 50257]))
    asr_match.heard = heard
    return 100.0 * difflib.SequenceMatcher(None, heard, clean(text), autojunk=False).ratio()


def natural_curve(aid: str) -> np.ndarray | None:
    """Đường tương quan miệng với tiếng của chính người trong source.mp4, làm mốc cho model."""
    import av as pyav

    from avatars.face_landmarks import GEO_FILE

    d = ROOT / "data" / "avatars" / aid
    if not (d / "source.mp4").is_file():
        return None
    with pyav.open(str(d / "source.mp4")) as c:
        if not c.streams.audio:
            return None
        rs = pyav.AudioResampler(format="s16", layout="mono", rate=24000)
        pcm = np.concatenate([f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)])
    mouth = np.load(d / GEO_FILE)["mouth_open"]
    return lag_curve(vowel_envelope(pcm, len(mouth)), mouth)


def main() -> int:
    ap = argparse.ArgumentParser(description="Đo và chốt độ khớp môi cho 3 model")
    ap.add_argument("--avatar_id", nargs="+", default=[])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--text", default=TEST_TEXT)
    ap.add_argument("--out", default="debug_preload_aligned")
    ap.add_argument("--tag", default="new", help="Nhãn của lượt đo trong sync_results.json")
    ap.add_argument("--offset", type=int, default=None, help="Ép độ dịch môi, mặc định đo ở 0 rồi đo lại với độ dịch tìm được")
    ap.add_argument("--enhance", action="store_true", help="Chạy cả bước làm nét (chậm), mặc định tắt vì không đổi hình dáng miệng")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--natural", action="store_true")
    args = ap.parse_args()
    if not args.enhance:
        os.environ["ENHANCE_MODE"] = "off"

    base = ROOT / "data" / "avatars"
    ids = args.avatar_id or sorted(d.name for d in base.iterdir() if (d / "frames").is_dir())
    if args.natural:
        for a in ids:
            c = natural_curve(a)
            print(f"{a}: " + ("không có source.mp4 kèm tiếng" if c is None else "video gốc lệch %+.2f khung (r=%.2f)" % peak_of(c)))
        return 0
    refs = [c for c in map(natural_curve, ids) if c is not None]
    natural_ref = peak_of(np.mean(refs, axis=0))[0] if refs else 0.0
    print(f"Mốc video gốc: {natural_ref:+.2f} khung, gộp {len(refs)} nhân vật")

    from avatars import create_avatar
    from avatars.coords import load_coords
    from avatars.face_landmarks import GEO_FILE
    from server.model_weights import get_cpu_model_info
    from utils.device import configure_runtime

    configure_runtime()
    out = Path(args.out).resolve()
    (out / "wav").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(exist_ok=True)
    store = out / "sync_results.json"
    rows = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}
    for a in ids:  # tạo giọng trước cho mọi nhân vật, dùng lại ở các lượt đo sau
        wav = out / "wav" / f"{a}.wav"
        if not wav.is_file():
            from tts.local_vixtts import synthesize_wav_bytes

            wav.write_bytes(synthesize_wav_bytes(args.text, str(base / a / "ref.wav"), "vi"))
    chosen: dict[str, int] = {}
    for m in args.models:
        usable = []
        for a in ids:
            info = get_cpu_model_info(a)[m]
            if info["available"]:
                usable.append(a)
            else:
                print(f"{a} {m}: bỏ qua, {info['hint'] or info['error'] or info['status']}")
        if not usable:
            continue

        def measure(off: int, name: str) -> tuple[float, float]:
            curves = []
            for a in usable:
                pcm = read_wav(out / "wav" / f"{a}.wav")
                n = int(round(pcm.size / 24000 * FPS))
                env, vowel = audio_envelope(pcm, n), vowel_envelope(pcm, n)
                quiet = silent_runs(env)
                av = create_avatar(model=m, avatar_id=a)
                coords, _ = load_coords(av.avatar_dir, "wav2lip")
                geo = np.load(base / a / GEO_FILE)
                frames, idxs = render(av, pcm, off)
                meas = measure_frames(frames, [coords[i] for i in idxs], [float(geo["roll"][i]) for i in idxs])
                curves.append(lag_curve(vowel, meas["open"]))
                lag, r = peak_of(curves[-1])
                natural = np.array([geo["mouth_tilt"][i] - geo["roll"][i] for i in idxs])
                te = meas["tilt_err"] - np.nanmedian(natural)
                ok = ~np.isnan(te)
                key = f"{args.tag}|{a}|{m}"
                row = rows.setdefault(key, {})
                row[name] = {
                    "offset": off, "lag": round(lag, 2), "r": round(r, 3), "frames": n, "affine": bool(getattr(av, "affine_align", False)),
                    "tilt_err_abs": round(float(np.abs(te[ok]).mean()), 2), "tilt_err_p95": round(float(np.percentile(np.abs(te[ok]), 95)), 2),
                    "tilt_vs_roll": round(float(np.polyfit(geo["roll"][idxs][ok], te[ok], 1)[0]), 3),
                    "open_silence": round(float(meas["open"][quiet].mean()), 4) if quiet.any() else None,
                    "open_speech": round(float(meas["open"][~quiet].mean()), 4),
                }
                if "asr_match" not in row:
                    row["asr_match"] = round(asr_match(pcm, args.text), 1)
                    row["heard"] = asr_match.heard
                np.savez_compressed(out / "frames" / f"{args.tag}_{a}_{m}.npz", idxs=idxs, env=env, vowel=vowel, **meas)
                rolls = np.abs(geo["roll"][idxs])
                for k in {int(np.argmax(rolls * (env > 0.55))), int(np.argmax(meas["open"]))}:
                    cv2.imwrite(str(out / "frames" / f"{args.tag}_{a}_{m}_{k:03d}.png"), frames[k])
                print(f"{args.tag} {a:10s} {m:10s} {name:6s} {json.dumps(row[name])}", flush=True)
                store.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                av = None
            lag, r = peak_of(np.mean(curves, axis=0))
            rows[f"{args.tag}|ALL|{m}|{name}"] = {"offset": off, "lag": round(lag, 2), "lag_vs_source": round(lag - natural_ref, 2), "r": round(r, 3), "avatars": len(curves)}
            print(f"{args.tag} GỘP {len(curves)} nhân vật {m} {name}: offset={off:+d} lag={lag:+.2f} so với video gốc={lag - natural_ref:+.2f} r={r:.2f}", flush=True)
            return lag, r

        off = args.offset or 0
        lag, _ = measure(off, "before")
        # So với video gốc chứ không so với 0: người quay cũng mở miệng trước khi dải nguyên âm to lên, kéo về 0 thì miệng trễ
        # Trong vòng 1 khung thì để yên, vì sai số của phép đo cũng cỡ nửa khung
        rel = lag - natural_ref
        need = int(np.sign(rel) * np.ceil(abs(rel) - 1.0)) if abs(rel) > 1.0 else 0
        if args.offset is None and need:
            off = need
            measure(off, "after")
        chosen[m] = off
        store.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.write:
        path = ROOT / "data" / "avatar_profiles.json"
        prof = json.loads(path.read_text(encoding="utf-8"))
        for m, off in chosen.items():
            key = f"{m}_lip_offset_frames"
            prof.setdefault("default", {})[key] = int(off)
            for a in ids:  # giá trị riêng của nhân vật đè lên mặc định nên phải ghi cả hai
                if key in prof.get(a, {}):
                    prof[a][key] = int(off)
        path.write_text(json.dumps(prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Đã ghi", chosen, "vào", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
