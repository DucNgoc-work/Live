"""
Chuẩn bị dữ liệu huấn luyện Ultralight cho từng nhân vật.

Đường A, video quay thật (tốt nhất, 1-5 phút, mặt thẳng, giọng rõ): đặt ở data/raw_videos/<id>.mp4
  python training/ultralight/prepare_dataset.py --avatar_id minhthu
Đường B, chưa có video nói dài: viXTTS đọc kịch bản bằng giọng của nhân vật, MuseTalk dựng khẩu hình (cần GPU)
  python training/ultralight/prepare_dataset.py --avatar_id all --bootstrap-from-musetalk

Có video thật thì luôn ưu tiên đường A. Ghi ra data/ultralight_train/<id>/:
  dataset.npz    targets [N,160,160,3], bases [M,160,160,3], base_idx [N], windows [N,16384] float16, segment [N]
  train_src.mp4  video nguồn 25fps kèm tiếng, để xem lại
  preview.jpg    ảnh nền | ảnh đã che | ảnh đích
  meta.json
Cắt ảnh và cắt âm thanh dùng đúng các hàm trong avatars/ultralight/core.py mà lúc suy luận cũng dùng.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import torch

from avatars.coords import load_coords
from avatars.ultralight import core

ALL_IDS = ("chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "thu")
OUT_ROOT = ROOT / "data" / "ultralight_train"
RAW_ROOT = ROOT / "data" / "raw_videos"
FPS, TTS_SR = 25, 24000

# Kịch bản khoảng 90 giây, đủ âm môi b/p/m/v/ph, nguyên âm mở a/o/ô/ơ, âm tròn u/ư và các phụ âm đầu còn lại
SCRIPT = (
    "Xin chào mọi người, rất vui được gặp lại cả nhà trong buổi hôm nay.",
    "Ba má bảo bé Bin bưng bát bún bò ra bàn.",
    "Mẹ mua một mớ rau muống và mấy quả mướp mềm.",
    "Phong phú và phù hợp với mọi gia đình Việt Nam.",
    "Ồ, to quá! Cô ơi, cho tôi xin một tô phở bò nhé.",
    "Từ từ thôi, đừng vội, mưa vừa mới tạnh ngoài ngõ.",
    "Sáng sớm, sương xuống se se lạnh trên xóm nhỏ.",
    "Lan nói là Linh nấu lẩu nấm ngon lắm luôn.",
    "Trời trong xanh, chim chóc ríu rít trên cành tre.",
    "Uống một ngụm nước dừa tươi, mát rượi cả người.",
    "Khách hàng hỏi giá, chúng tôi trả lời ngay lập tức.",
    "Giòn rụm, béo ngậy, thơm lừng mùi bơ và phô mai.",
    "Ngày nghỉ, cả nhà cùng nhau nghe nhạc và ngắm hoa.",
    "Đặt hàng ngay hôm nay để được giảm giá năm mươi phần trăm.",
    "Yêu thương, chia sẻ, và luôn mỉm cười mỗi ngày.",
    "Quả xoài chín vàng ươm, ngọt lịm, ăn hoài không chán.",
    "Bạn ơi, bấm vào giỏ hàng, chọn màu, rồi thanh toán nhé.",
    "Ông Tư thổi sáo, bà Bảy múa quạt, ai cũng vỗ tay.",
    "Chất vải mềm, thoáng, mặc mùa hè không hề bị bí.",
    "Hôm qua tôi đi công viên, gặp một chú chó rất to.",
    "Áo ấm, ủng cao su, ô che mưa, tất cả đều có sẵn.",
    "Cảm ơn mọi người đã theo dõi, hẹn gặp lại vào tối mai.",
)


def pick_source(aid: str, bootstrap: bool) -> tuple[str, str]:
    """(real_video | musetalk_bootstrap | '', lý do khi không làm được)"""
    if next(RAW_ROOT.glob(f"{aid}.mp4"), None):
        return "real_video", ""
    if not bootstrap:
        return "", f"chưa có data/raw_videos/{aid}.mp4; thêm --bootstrap-from-musetalk để tự tạo dữ liệu"
    d = core.AVATARS_DIR / aid
    missing = [n for n in ("coords_ultralight.json", "coords_musetalk.json", "ref.wav") if not (d / n).is_file()]
    if not any(next((d / s).glob("*.*g"), None) for s in ("frames", "full_imgs")):
        missing.append("source.mp4")
    return ("", "thiếu " + ", ".join(f"data/avatars/{aid}/{n}" for n in missing)) if missing else ("musetalk_bootstrap", "")


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_wav(path: Path, pcm: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


def xywh_boxes(aid: str) -> list[tuple[int, int, int, int]]:
    """coords_ultralight.json của nhân vật, đổi sang (y1, y2, x1, x2)."""
    boxes, _ = load_coords(str(core.AVATARS_DIR / aid), "ultralight")
    return [(y, y + h, x, x + w) for x, y, w, h in boxes]


# ---------- đường B ----------

def synth_script(aid: str, lines: tuple[str, ...]) -> list[Path]:
    """Đọc kịch bản bằng giọng ref.wav. Câu đã có thì dùng lại."""
    from utils.audio import decode_bytes_to_pcm16

    folder = OUT_ROOT / aid / "wav"
    paths = [folder / f"{i:02d}.wav" for i in range(len(lines))]
    todo = [(t, p) for t, p in zip(lines, paths) if not p.is_file()]
    if todo:
        from tts.local_vixtts import ensure_loaded, synthesize_wav_bytes

        ref = str(core.AVATARS_DIR / aid / "ref.wav")
        if not ensure_loaded("models/vixtts", ref):
            raise RuntimeError("Không nạp được viXTTS.")
        for text, p in todo:
            write_wav(p, decode_bytes_to_pcm16(synthesize_wav_bytes(text, ref, "vi"), target_rate=TTS_SR, trim_silence=False), TTS_SR)
    total = sum(read_wav(p).size for p in paths) / TTS_SR
    print(f"  Giọng đọc: {len(paths)} câu, {total:.1f} giây", flush=True)
    return paths


def unload_tts() -> None:
    from tts import local_vixtts

    local_vixtts._MODEL = None
    local_vixtts._LATENT_CACHE.clear()
    release()


def render_teacher(aid: str, wavs: list[Path], out_dir: Path) -> dict:
    """MuseTalk dựng từng câu trên khung nền thật, lấy luôn ảnh sau khi ghép (trước khi nén video)."""
    from avatars import create_avatar
    from utils.audio import to_float16k
    from utils.device import ensure_ffmpeg_on_path, video_encoder_args

    os.environ["ENHANCE_MODE"] = "off"  # làm nét là bước sau khi ghép, không thuộc phần mạng cần học
    av = create_avatar(model="musetalk", avatar_id=aid)
    boxes = xywh_boxes(aid)
    if len(boxes) != len(av.frames):
        raise ValueError(f"coords_ultralight.json có {len(boxes)} khung nhưng nhân vật có {len(av.frames)} khung hình.")

    def upright(frame: np.ndarray, idx: int) -> np.ndarray:  # giống UltralightAvatar._upright_face lúc suy luận
        face = av.upright_crop(frame, boxes[idx], idx)
        return core.crop_face(face, (0, face.shape[0], 0, face.shape[1]))

    seen: list[int] = []
    next_frame = av.next_base_frame

    def spy():
        idx, frame = next_frame()
        seen.append(idx)
        return idx, frame

    av.next_base_frame = spy
    targets, base_idx, segment, clips = [], [], [], []
    h, w = av.frames[0].shape[:2]
    silent = out_dir / "v.mp4"
    proc = subprocess.Popen(
        [ensure_ffmpeg_on_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "pipe:0",
         *video_encoder_args(), str(silent)], stdin=subprocess.PIPE)
    try:
        for s_i, wav in enumerate(wavs):
            pcm = read_wav(wav)
            n = int(round(pcm.size / TTS_SR * FPS))
            pcm = np.pad(pcm, (0, max(0, n * TTS_SR // FPS - pcm.size)))[: n * TTS_SR // FPS]
            av.begin_sentence(n, s_i)
            av._sentence_path = []  # đi tiếp ping-pong để phủ hết các tư thế đầu, không quay về ảnh preview mỗi câu
            seen.clear()
            frames, _ = av.render_muxed_frames(pcm, n_frames=n, fps=FPS, batch_size=av.muxed_batch_size, sample_rate=TTS_SR)
            av.sentence_enhancer.flush()
            if len(frames) != n or len(seen) != n:
                raise RuntimeError(f"Câu {s_i}: cần {n} khung nhưng dựng được {len(frames)}.")
            for idx, frame in zip(seen, frames):
                targets.append(upright(frame, idx))
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            base_idx += seen
            segment += [s_i] * n
            clips.append(pcm)
            print(f"  MuseTalk câu {s_i + 1}/{len(wavs)}: {n} khung", flush=True)
    finally:
        proc.stdin.close()
        proc.wait(timeout=120)
    bases = np.stack([upright(av.frames[i], i) for i in range(len(av.frames))])
    write_wav(out_dir / "a.wav", np.concatenate(clips), TTS_SR)
    subprocess.run([ensure_ffmpeg_on_path(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(out_dir / "a.wav"), "-c:v", "copy", "-c:a", "aac",
                    "-shortest", str(out_dir / "train_src.mp4")], check=True)
    silent.unlink()
    (out_dir / "a.wav").unlink()
    av.unload_nets()
    from avatars.base_avatar import release_lip_nets

    release_lip_nets()
    release()
    return {"targets": np.stack(targets), "bases": bases, "base_idx": np.array(base_idx), "segment": np.array(segment), "upright": av.affine_align and av._geo is not None,
            "speech": [to_float16k(c, TTS_SR) for c in clips]}


# ---------- đường A ----------

def _load_s3fd():
    """S3FD ở models/s3fd.pth, hoặc bản torch đã tải sẵn trong bộ đệm. Không tự tải."""
    from avatars.wav2lip.face_detection.detection.sfd.net_s3fd import s3fd

    path = next((p for p in (core.MODELS_DIR / "s3fd.pth", Path(torch.hub.get_dir()) / "checkpoints" / "s3fd-619a316812.pth") if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Thiếu models/s3fd.pth (hoặc bộ SCRFD + PFLD trong models/) để tìm khuôn mặt trong video.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = s3fd()
    net.load_state_dict(torch.load(str(path), map_location=device, weights_only=True))
    return net.to(device).eval(), device


def detect_boxes(aid: str, paths: list[str]) -> list[tuple[int, int, int, int]]:
    """Khung mũi-cằm cho từng khung của video quay thật, cùng quy ước với coords_ultralight.json."""
    fh, fw = cv2.imread(paths[0]).shape[:2]
    if all((core.MODELS_DIR / n).is_file() for n in ("scrfd_2.5g_kps.onnx", "checkpoint_epoch_335.pth.tar")):
        from avatars.face_landmarks import build_coords

        boxes = build_coords(paths, ("ultralight",))["ultralight"]
    else:
        # Không có landmark: lấy khung mặt S3FD rồi áp đúng tỉ lệ giữa hai bộ tọa độ đã có của chính nhân vật này
        from avatars.ultralight.genavatar import _smooth_boxes_xywh
        from avatars.wav2lip.genavatar import _detect_s3fd_box, _interpolate_keyframe_boxes

        pack = _load_s3fd()
        ref = [cv2.imread(str(p)) for p in sorted((core.AVATARS_DIR / aid / "frames").glob("*.jpg"))[::25]]
        ul = np.array(load_coords(str(core.AVATARS_DIR / aid), "ultralight")[0], dtype=np.float32)[::25]
        pairs = [(u, _detect_s3fd_box(f, pack)) for u, f in zip(ul, ref)]
        pairs = np.array([[*u, *f] for u, f in pairs if f], dtype=np.float32)
        if len(pairs) < 3:
            raise ValueError(f"'{aid}' chưa có khung hình và coords_ultralight.json để làm chuẩn tỉ lệ khuôn mặt.")
        ux, uy, uw, _, wx, wy, ww, wh = pairs.T
        kx, ky, ks = np.median((ux - wx) / ww), np.median((uy - wy) / wh), np.median(uw / ww)
        keys = {i: b for i in range(0, len(paths), 2) if (b := _detect_s3fd_box(cv2.imread(paths[i]), pack))}
        if len(keys) < 0.4 * len(paths):
            raise ValueError(f"Chỉ thấy khuôn mặt ở {len(keys)}/{len(paths) // 2} khung, video không dùng được.")
        faces = _interpolate_keyframe_boxes(len(paths), keys, next(iter(keys.values())))
        boxes = [[x + kx * w, y + ky * h, ks * w, ks * w] for x, y, w, h in faces]
        boxes = _smooth_boxes_xywh([[int(round(v)) for v in b] for b in boxes], fw, fh, window=9)
    return [(int(y), int(y + h), int(x), int(x + w)) for x, y, w, h in boxes]


def load_real_video(aid: str, out_dir: Path) -> dict:
    from utils.device import ensure_ffmpeg_on_path

    ff, src = ensure_ffmpeg_on_path(), RAW_ROOT / f"{aid}.mp4"
    tmp = out_dir / "raw_frames"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()

    def run(*args):
        r = subprocess.run([ff, "-y", "-loglevel", "error", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise RuntimeError(f"FFmpeg: {r.stderr.strip()[:300]}")

    try:
        run("-i", str(src), "-r", str(FPS), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(out_dir / "train_src.mp4"))
        run("-i", str(out_dir / "train_src.mp4"), "-q:v", "1", str(tmp / "%06d.jpg"))
        run("-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_dir / "a.wav"))
        speech = read_wav(out_dir / "a.wav").astype(np.float32) / 32768.0
        (out_dir / "a.wav").unlink()
        paths = sorted(str(p) for p in tmp.glob("*.jpg"))
        n = min(len(paths), int(speech.size / 16000 * FPS))
        if n < 20 * FPS:
            raise ValueError(f"Video chỉ có {n / FPS:.1f} giây hình kèm tiếng, cần ít nhất 20 giây (nên 1-5 phút).")
        boxes = detect_boxes(aid, paths[:n])
        targets = np.stack([core.crop_face(cv2.imread(p), b) for p, b in zip(paths, boxes)])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    release()
    seg_len, step = 8 * FPS, 16000 // FPS
    segment = np.arange(n) // seg_len
    return {"targets": targets, "bases": targets[:0], "base_idx": np.full(n, -1), "segment": segment,
            "speech": [speech[k * seg_len * step : min(n, (k + 1) * seg_len) * step] for k in range(int(segment[-1]) + 1)]}


# ---------- chung ----------

def prepare_one(aid: str, source: str, wavs: list[Path] | None) -> dict:
    t0 = time.perf_counter()
    out_dir = OUT_ROOT / aid
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_real_video(aid, out_dir) if source == "real_video" else render_teacher(aid, wavs, out_dir)

    from avatars.ultralight.audio2feature import Audio2Feature

    hubert = Audio2Feature(model_path=str(core.HUBERT_DIR))
    windows = []
    for k, speech in enumerate(data.pop("speech")):
        feat, pad = core.sentence_hubert(hubert, speech)
        windows += [core.hubert_window(feat, pad, i, FPS).reshape(-1).astype(np.float16) for i in range(int((data["segment"] == k).sum()))]
    del hubert
    release()
    data["windows"] = np.stack(windows)
    n = len(data["targets"])
    if not (len(data["windows"]) == len(data["base_idx"]) == len(data["segment"]) == n) or not np.isfinite(data["windows"]).all():
        raise RuntimeError("Số khung hình và số cửa sổ âm thanh không khớp.")
    upright = bool(data.pop("upright", False))
    np.savez(out_dir / "dataset.npz", **data)

    rows = []
    for i in np.linspace(0, n - 1, 5).astype(int):
        base = data["bases"][data["base_idx"][i]] if data["base_idx"][i] >= 0 else data["targets"][(i + n // 2) % n]
        masked = (data["bases"][data["base_idx"][i]] if data["base_idx"][i] >= 0 else data["targets"][i]).copy()
        masked[5:150, 5:155] = 0
        rows.append(np.hstack([base, masked, data["targets"][i]]))
    cv2.imwrite(str(out_dir / "preview.jpg"), np.vstack(rows))
    meta = {"avatar_id": aid, "source_type": source, "fps": FPS, "frames": n, "seconds": round(n / FPS, 2), "segments": int(data["segment"].max()) + 1,
            "audio_mode": core.AUDIO_MODE, "img_size": core.IMG_SIZE, "context": [core.CONTEXT, core.CONTEXT], "upright": upright}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Xong {aid}: {n} khung ({n / FPS:.1f}s), {source}, {time.perf_counter() - t0:.0f}s -> {out_dir / 'dataset.npz'}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Chuẩn bị dữ liệu huấn luyện Ultralight")
    ap.add_argument("--avatar_id", nargs="+", required=True, help="Một hay nhiều ID, hoặc 'all'")
    ap.add_argument("--bootstrap-from-musetalk", action="store_true", help="Chưa có video thật thì dùng viXTTS + MuseTalk để tạo dữ liệu")
    ap.add_argument("--lines", type=int, default=len(SCRIPT), help="Chỉ dùng N câu đầu của kịch bản (để thử nhanh)")
    ap.add_argument("--force", action="store_true", help="Làm lại cả nhân vật đã có dataset.npz")
    args = ap.parse_args()
    ids = list(ALL_IDS) if "all" in args.avatar_id else args.avatar_id

    jobs, failed = [], []
    for aid in ids:
        source, why = pick_source(aid, args.bootstrap_from_musetalk)
        old = core.read_json(OUT_ROOT / aid / "meta.json")
        if not source:
            print(f"[BỎ QUA] {aid}: {why}")
            failed.append(aid)
        elif old.get("source_type") == source and (OUT_ROOT / aid / "dataset.npz").is_file() and not args.force:
            print(f"[ĐÃ CÓ] {aid}: {old['frames']} khung, {source}")
        else:
            jobs.append((aid, source))
    if any(s == "musetalk_bootstrap" for _, s in jobs) and not torch.cuda.is_available():
        print("[LỖI] Đường B cần GPU CUDA để chạy MuseTalk.")
        return 1

    # Đọc giọng cho tất cả trước rồi mới nạp MuseTalk, để hai model không cùng nằm trên card 8GB
    wavs: dict[str, list[Path]] = {}
    for aid, source in list(jobs):
        if source == "musetalk_bootstrap":
            print(f"===== {aid}: đọc kịch bản =====", flush=True)
            try:
                wavs[aid] = synth_script(aid, SCRIPT[: max(2, args.lines)])
            except Exception as exc:
                print(f"[LỖI] {aid}: {exc}")
                failed.append(aid)
                jobs.remove((aid, source))
    if wavs:
        unload_tts()
    for aid, source in jobs:
        print(f"===== {aid}: {source} =====", flush=True)
        try:
            prepare_one(aid, source, wavs.get(aid))
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"[LỖI] {aid}: {exc}", flush=True)
            failed.append(aid)
            release()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
