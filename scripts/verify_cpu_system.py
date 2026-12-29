"""
Kiểm tra tổng thể hệ thống trọng số chạy CPU (cổng 8030, tạm bỏ GPU/MuseTalk):
1. Kiểm tra strict=True trên CPU cho Wav2Lip, Ultralight (nếu có), SCRFD ONNX và viXTTS.
2. Kiểm tra khóa cache make_chunk_id phân biệt rõ theo weight_name + model_name.
3. Kiểm tra đủ 7 nhân vật: ref_voice.wav (24kHz, mono, 16-bit PCM), source.mp4 (25/1 CFR), frames, face_imgs, coords, idle_indices.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from server.model_weights import (
    get_models_status,
    validate_onnx_weight,
    validate_ultralight_weight,
    validate_wav2lip_weight,
)
from server.muxed_renderer import make_chunk_id


def check_wav(p: Path) -> dict:
    if not p.is_file():
        return {"ok": False, "err": "missing"}
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0 if sw == 2 else np.zeros(1, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    ok = (sr == 24000 and ch == 1 and sw == 2 and nf > 0 and rms > 0.005)
    return {
        "ok": ok,
        "sr": sr,
        "ch": ch,
        "bits": sw * 8,
        "dur_s": round(nf / float(max(1, sr)), 2),
        "rms": round(rms, 4),
    }


def check_mp4_fps(p: Path) -> dict:
    if not p.is_file():
        return {"ok": False, "err": "missing"}
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"ok": True, "err": "no_ffprobe"}
    pr = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate,avg_frame_rate,nb_frames,width,height",
            "-of", "json", str(p),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
    )
    if pr.returncode != 0:
        return {"ok": False, "err": pr.stderr.strip()}
    streams = (json.loads(pr.stdout) or {}).get("streams") or []
    if not streams:
        return {"ok": False, "err": "no_video_stream"}
    st = streams[0]
    rfr = st.get("r_frame_rate", "")
    afr = st.get("avg_frame_rate", "")
    ok = (rfr == "25/1" and afr == "25/1")
    return {
        "ok": ok,
        "r_fps": rfr,
        "avg_fps": afr,
        "wh": f"{st.get('width')}x{st.get('height')}",
        "frames": st.get("nb_frames", ""),
    }


def main():
    print("=== 1. STRICT CPU WEIGHT VALIDATION ===")
    w2l = validate_wav2lip_weight(ROOT / "models" / "wav2lip.pth", force=True)
    print("  wav2lip.pth:", w2l)
    assert w2l["ok"], f"wav2lip.pth failed: {w2l}"

    tam_ul = validate_ultralight_weight(ROOT / "data" / "avatars" / "tam" / "ultralight.pth", force=True)
    print("  tam/ultralight.pth:", tam_ul)
    assert tam_ul["ok"], f"tam/ultralight.pth failed: {tam_ul}"

    scrfd = validate_onnx_weight(ROOT / "models" / "scrfd_2.5g_kps.onnx", force=True)
    print("  scrfd_2.5g_kps.onnx:", scrfd)
    assert scrfd["ok"], f"scrfd onnx failed: {scrfd}"

    st = get_models_status("minhthu")
    print("  active_model:", st["active_model"], "| active_weight:", st["active_weight"], "| sha256:", st["active_sha256"])
    print("  models_list keys:", [m["key"] for m in st["models_list"]])
    assert "musetalk" not in [m["key"] for m in st["models_list"]]
    vx = st["support_weights"]["vixtts"]
    print("  vixtts:", {k: vx[k] for k in ("status", "size_mb", "sha256", "config_exists", "vocab_exists", "mode")})
    assert vx["status"] == "ready"

    print("\n=== 2. CACHE KEY WEIGHT DIFFERENTIATION ===")
    c1 = make_chunk_id("minhthu", "wav2lip", "xin chao", "ref_voice.wav", weight_name="wav2lip.pth@aaaa1111")
    c2 = make_chunk_id("minhthu", "wav2lip_gan", "xin chao", "ref_voice.wav", weight_name="wav2lip_gan.pth@bbbb2222")
    c3 = make_chunk_id("minhthu", "ultralight", "xin chao", "ref_voice.wav", weight_name="ultralight.pth@cccc3333")
    c4 = make_chunk_id("minhthu", "wav2lip", "xin chao", "ref_voice.wav", weight_name="wav2lip.pth@dddd4444")
    print(f"  w2l={c1} | gan={c2} | ul={c3} | w2l_new_sha={c4}")
    assert len({c1, c2, c3, c4}) == 4, "Cache keys collided!"

    print("\n=== 3. 7-AVATAR COMPLETENESS AUDIT ===")
    expected = ["chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu"]
    all_ok = True
    for aid in expected:
        d = ROOT / "data" / "avatars" / aid
        wav = check_wav(d / "ref_voice.wav")
        mp4 = check_mp4_fps(d / "source.mp4")
        frames_n = len(list((d / "frames").glob("*.jpg"))) + len(list((d / "frames").glob("*.png"))) if (d / "frames").is_dir() else 0
        faces_n = len(list((d / "face_imgs").glob("*.jpg"))) + len(list((d / "face_imgs").glob("*.png"))) if (d / "face_imgs").is_dir() else 0
        cpkl = (d / "coords.pkl").is_file()
        cjson = (d / "coords.json").is_file()
        idle_n = len(json.loads((d / "idle_indices.json").read_text(encoding="utf-8"))) if (d / "idle_indices.json").is_file() else 0
        ul_ok = (d / "ultralight.pth").is_file()
        row_ok = wav["ok"] and mp4["ok"] and frames_n > 0 and faces_n > 0 and cpkl and cjson and idle_n > 0
        if not row_ok:
            all_ok = False
        flag = "PASS" if row_ok else "FAIL"
        print(
            f"  [{flag}] {aid:10s} | wav={wav.get('sr')}Hz/{wav.get('ch')}ch/{wav.get('bits')}b/{wav.get('dur_s')}s rms={wav.get('rms')} "
            f"| mp4={mp4.get('r_fps')}/{mp4.get('avg_fps')} {mp4.get('wh')} f={mp4.get('frames')} "
            f"| frames={frames_n} faces={faces_n} pkl={cpkl} json={cjson} idle={idle_n} ul={ul_ok}"
        )

    print("\nALL_CPU_CHECKS:", "PASS" if all_ok else "WARN_SOME_AVATAR_FAILED")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
