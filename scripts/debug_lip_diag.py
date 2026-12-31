"""Đo độ khớp khẩu hình.

1. Lệch model: cho model nói lại đúng âm thanh của source.mp4, dịch âm thanh từng bước 20 ms rồi so vùng miệng
   dự đoán với miệng thật trong video. Sai số nhỏ nhất ở mốc nào thì model lệch chừng đó.
2. Lệch khi phát: chạy hai track WebRTC theo thời gian thực, so PTS của từng khung miệng với PTS âm thanh.

  venv\\Scripts\\python.exe scripts\\debug_lip_diag.py [--avatars all] [--models wav2lip,musetalk]
"""
import argparse
import asyncio
import os

import _common as c
import cv2
import numpy as np

from avatars import create_avatar
from streamout.webrtc import AvatarAudioTrack, AvatarVideoTrack

OFFSETS = list(range(-100, 101, 20))


def model_offset(avatar, avatar_id: str, max_frames: int):
    src = os.path.join("data", "avatars", avatar_id, "source.mp4")
    pcm = c.load_audio(src, 16000).astype(np.float32) / 32768.0
    n = len(avatar.frames)
    # Khung tách nguyên bản ở 24 FPS hoặc lấy mẫu lại 25 FPS: suy ra từ số khung
    fps = 25.0 if abs(n - pcm.size / 640.0) < 5 else c.video_fps(src)
    step = max(1, (n - 24) // max_frames)
    ks = list(range(12, n - 12, step))
    err = []
    for off in OFFSETS:
        total = 0.0
        for s in range(0, len(ks), avatar.batch_size):
            batch = ks[s:s + avatar.batch_size]
            chunks = []
            for k in batch:
                # Cắt sao cho khung cần tính rơi đúng chỉ số 25 của cửa sổ 2 giây
                a = int(round((k / fps + off / 1000.0) * 16000)) - 16000
                win = np.zeros(32000, np.float32)
                lo, hi = max(0, a), min(pcm.size, a + 32000)
                win[lo - a:hi - a] = pcm[lo:hi]
                chunks.append(avatar.extract_audio_chunks(win, 26)[25])
            preds = avatar.infer_batch_preds(batch, chunks, ref_indices=[(k + n // 3) % n for k in batch])
            for k, p in zip(batch, preds):
                y1, y2, x1, x2 = avatar.get_face_yxyx(k, avatar.frames[k].shape[:2])
                real = cv2.resize(avatar.frames[k][y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
                # Đưa về hộp mặt gốc trước (Wav2Lip xuất ảnh đã xoay thẳng)
                p = cv2.resize(avatar._pred_to_box(p, k, (y1, y2, x1, x2)), (96, 96), interpolation=cv2.INTER_AREA)
                total += float(np.abs(p[54:88, 24:72].astype(np.float32) - real[54:88, 24:72]).mean())
        err.append(total / len(ks))
    e = np.array(err)
    i = int(e.argmin())
    best = float(OFFSETS[i])
    if 0 < i < len(e) - 1:
        denom = e[i - 1] - 2 * e[i] + e[i + 1]
        best += 20.0 * 0.5 * (e[i - 1] - e[i + 1]) / denom if denom > 1e-9 else 0.0
    return best, e


async def playback(avatar_id: str, model: str, seconds: float):
    audio = AvatarAudioTrack()
    video = await asyncio.to_thread(AvatarVideoTrack, "", audio, avatar_id, model, 25)
    pcm = np.resize(c.avatar_audio(avatar_id, 48000), int(seconds * 48000))
    seen, stop = [], False

    async def pull_audio():
        while not stop:
            await audio.recv()

    async def pull_video():
        while not stop:
            f = await video.recv()
            m = dict(video.last_sync_metrics)
            start = audio.get_utterance_start(video._utterance_id)
            if m["pair_index"] >= 0 and start is not None:
                pts = f.pts / 90000 - video._pts_shift / 90000
                seen.append((m["pair_index"], (pts - start / 48000 - m["pair_index"] / 25) * 1000))

    tasks = [asyncio.ensure_future(pull_audio()), asyncio.ensure_future(pull_video())]
    await asyncio.sleep(1.0)
    t0 = asyncio.get_event_loop().time()
    audio.put_pcm(pcm)
    while audio.get_utterance_start(video._utterance_id) is None:
        await asyncio.sleep(0.005)
    opened = (asyncio.get_event_loop().time() - t0) * 1000
    await asyncio.sleep(audio._active_utt_total_samples / 48000 + 0.4)
    stop = True
    await asyncio.gather(*tasks)
    total = audio._active_utt_total_samples // 1920
    shown = [k for k, _ in seen if k < total]
    res = {
        "ready": video.model_ready, "open_ms": opened, "total": total, "shown": len(set(shown)),
        "max_off": max((abs(o) for _, o in seen), default=float("nan")),
        "held": video._mid_utterance_idle_cuts, "underruns": audio._utt_underruns,
    }
    video.release()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatars", default="chinh")
    ap.add_argument("--models", default=",".join(c.MODELS))
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--skip-playback", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()
    ids = c.list_avatars() if args.avatars == "all" else args.avatars.split(",")
    for model in args.models.split(","):
        best = []
        for a in ids:
            if not args.skip_model:
                avatar = create_avatar(model, a)
                if avatar.ready:
                    b, e = model_offset(avatar, a, args.frames)
                    best.append(b)
                    print(f"[model] {model:10s} {a:11s} lệch {b:+6.1f} ms | độ nhạy với âm thanh "
                          f"{(e.max() - e.min()) / e.min() * 100:4.1f}% | sai số {np.round(e, 2).tolist()}")
                else:
                    print(f"[model] {model:10s} {a:11s} chưa có trọng số, bỏ qua")
                avatar.release()
            if not args.skip_playback:
                r = asyncio.run(playback(a, model, args.seconds))
                print(f"[phát]  {model:10s} {a:11s} mở câu sau {r['open_ms']:4.0f} ms | lệch PTS tối đa {r['max_off']:.2f} ms | "
                      f"khung miệng đã phát {r['shown']}/{r['total']} | khung phải giữ lại {r['held']} | "
                      f"hụt tiếng {r['underruns']}" + ("" if r["ready"] else " | (dự phòng)"))
        if best:
            print(f"[model] {model:10s} TRUNG BÌNH {np.mean(best):+.1f} ms (âm: model cần tiếng sớm hơn)")


if __name__ == "__main__":
    main()
