"""
Kiểm tra tổng thể hệ thống trọng số chạy CPU (cổng 8030, tạm bỏ GPU/MuseTalk):
1. Kiểm tra strict=True trên CPU cho Wav2Lip, Ultralight (nếu có), SCRFD ONNX và viXTTS.
2. Kiểm tra khóa cache make_chunk_id phân biệt rõ theo weight_name + model_name.
3. Kiểm tra các nhân vật: ref.wav (24kHz, mono, 16-bit PCM), source.mp4 (25/1 CFR), frames, face_imgs, coords, idle_indices.

--quality: chỉ đo độ nét và độ phóng của mặt gốc, răng hở, khung lạc nguồn, rồi ghi vào mục "quality" của từng nhân vật
trong data/avatar_profiles.json. Không nạp model, chạy nhẹ.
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

from avatars.ultralight.core import find_weight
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


def measure_quality(aid: str) -> dict | None:
    """Số đo trên ảnh gốc, để biết nhân vật nào cần quay lại video nguồn."""
    import cv2

    d = ROOT / "data" / "avatars" / aid
    try:
        boxes = json.loads((d / "coords_wav2lip.json").read_text(encoding="utf-8"))
        with np.load(d / "mouth_masks.npz") as z:
            lips = z["lips"]
            pads = [int(v) for v in z["pads"]] if "pads" in z.files else [0, 10, 0, 0]
    except (OSError, KeyError, ValueError):
        return None
    boxes = boxes.get("coords", boxes) if isinstance(boxes, dict) else boxes
    files = sorted((d / "frames").glob("*.jpg")) or sorted((d / "frames").glob("*.png"))
    n = min(len(files), len(boxes), len(lips))
    if n < 2:
        return None
    from avatars.wav2lip.mouth_masks import wav2lip_box

    sharp, teeth, hists = [], [], []
    for i in range(n):
        img = cv2.imdecode(np.fromfile(str(files[i]), np.uint8), cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        hists.append(cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]), None))
        if i % 5:
            continue
        y1, y2, x1, x2 = wav2lip_box(boxes[i], *img.shape[:2], pads)
        face = cv2.resize(img[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA)
        sharp.append(cv2.Laplacian(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.int16)
        lip = cv2.resize(lips[i], (256, 256)) > 127
        # Răng: sáng và gần như không có sắc đỏ, khác hẳn môi
        white = lip & (lab[:, :, 0] > 120) & (lab[:, :, 1] < 143)
        teeth.append(white.sum() / max(1, lip.sum()) > 0.08)
    cuts = [i for i in range(1, n) if cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL) < 0.80]
    ratio = float(np.mean(teeth))
    return {
        "scale_factor": round(float(np.median([b[3] for b in boxes])) / 96.0, 2),
        "smile_teeth_ratio": round(ratio, 2),
        "teeth_open_warning": ratio > 0.5,
        "orig_laplacian_sharpness": round(float(np.median(sharp)), 1),
        "source_cut_frames": cuts,
    }


def run_quality() -> None:
    path = ROOT / "data" / "avatar_profiles.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for aid in ("chinh", "mai", "minhthu", "phuongloan", "thu"):
        q = measure_quality(aid)
        print(f"  {aid:10s} {q if q else 'thiếu dữ liệu'}")
        if q:
            data.setdefault(aid, {})["quality"] = q
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main():
    if "--quality" in sys.argv:
        run_quality()
        return
    print("=== 1. STRICT CPU WEIGHT VALIDATION ===")
    w2l = validate_wav2lip_weight(ROOT / "models" / "wav2lip.pth", force=True)
    print("  wav2lip.pth:", w2l)
    assert w2l["ok"], f"wav2lip.pth failed: {w2l}"

    for d in sorted((ROOT / "data" / "avatars").iterdir()):
        weight = find_weight(d.name)
        if weight:
            ul = validate_ultralight_weight(weight, force=True)
            print(f"  {d.name}/ultralight:", ul)
            assert ul["ok"], f"{weight} failed: {ul}"

    scrfd = validate_onnx_weight(ROOT / "models" / "scrfd_2.5g_kps.onnx", force=True)
    print("  scrfd_2.5g_kps.onnx:", scrfd)
    assert scrfd["ok"], f"scrfd onnx failed: {scrfd}"

    st = get_models_status("minhthu")
    print("  active_model:", st["active_model"], "| active_weight:", st["active_weight"], "| sha256:", st["active_sha256"])
    print("  models_list keys:", [m["key"] for m in st["models_list"]])
    assert [m["key"] for m in st["models_list"]] == ["wav2lip", "ultralight", "musetalk"]
    vx = st["support_weights"]["vixtts"]
    print("  vixtts:", {k: vx[k] for k in ("status", "size_mb", "sha256", "config_exists", "vocab_exists", "mode")})
    assert vx["status"] == "ready"

    print("\n=== 2. CACHE KEY WEIGHT DIFFERENTIATION ===")
    c1 = make_chunk_id("minhthu", "wav2lip", "xin chao", "ref.wav", weight_name="wav2lip.pth@aaaa1111")
    c2 = make_chunk_id("minhthu", "wav2lip_gan", "xin chao", "ref.wav", weight_name="wav2lip_gan.pth@bbbb2222")
    c3 = make_chunk_id("minhthu", "ultralight", "xin chao", "ref.wav", weight_name="ultralight.pth@cccc3333")
    c4 = make_chunk_id("minhthu", "wav2lip", "xin chao", "ref.wav", weight_name="wav2lip.pth@dddd4444")
    print(f"  w2l={c1} | gan={c2} | ul={c3} | w2l_new_sha={c4}")
    assert len({c1, c2, c3, c4}) == 4, "Cache keys collided!"

    print("\n=== 3. AVATAR COMPLETENESS AUDIT ===")
    expected = ["chinh", "mai", "minhthu", "phuongloan", "thu"]
    all_ok = True
    for aid in expected:
        d = ROOT / "data" / "avatars" / aid
        wav = check_wav(d / "ref.wav")
        mp4 = check_mp4_fps(d / "source.mp4")
        frames_n = len(list((d / "frames").glob("*.jpg"))) + len(list((d / "frames").glob("*.png"))) if (d / "frames").is_dir() else 0
        faces_n = len(list((d / "face_imgs").glob("*.jpg"))) + len(list((d / "face_imgs").glob("*.png"))) if (d / "face_imgs").is_dir() else 0
        cpkl = (d / "coords.pkl").is_file()
        cjson = (d / "coords.json").is_file()
        idle_n = len(json.loads((d / "idle_indices.json").read_text(encoding="utf-8"))) if (d / "idle_indices.json").is_file() else 0
        ul_ok = find_weight(aid) is not None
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
