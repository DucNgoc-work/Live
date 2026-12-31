"""Kiểm tra từng model chạy trên CUDA, tốc độ render thật và VRAM trước/sau khi chuyển model.

  venv\\Scripts\\python.exe scripts\\verify_models_gpu.py                 (nhân vật chinh, cả 3 model)
  venv\\Scripts\\python.exe scripts\\verify_models_gpu.py --avatars all
"""
import argparse
import time

import _common as c
import numpy as np
import torch

from streamout.webrtc import AvatarAudioTrack, AvatarVideoTrack

GB = 1024 ** 3


def devices(avatar) -> set[str]:
    mods = [getattr(avatar, "model", None), getattr(getattr(avatar, "unet", None), "model", None),
            getattr(getattr(avatar, "vae", None), "vae", None), getattr(getattr(avatar, "audio_feat", None), "model", None),
            getattr(getattr(avatar, "whisper", None), "whisper", None)]
    return {next(m.parameters()).device.type for m in mods if m is not None}


def check(model: str, avatar_id: str, seconds: float) -> bool:
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    audio = AvatarAudioTrack()
    t0 = time.perf_counter()
    video = AvatarVideoTrack("", audio, avatar_id, model, 25)
    load_s = time.perf_counter() - t0
    avatar = video.avatar
    if not video.model_ready:
        print(f"KHÔNG ĐẠT  {avatar_id:11s} {model:10s} chưa có model thật (thiếu trọng số), đang ở chế độ dự phòng")
        video.release()
        return False

    pcm = c.avatar_audio(avatar_id, 48000)
    n = int(seconds * 25)
    pcm = np.resize(pcm, n * 1920)
    times: dict[int, float] = {}
    store = video._store_ready_frame

    def timed(utt, k, frame):
        ok = store(utt, k, frame)
        times.setdefault(k, time.perf_counter())
        return ok

    video._store_ready_frame = timed
    for _ in range(2):  # lần 2 mới đo, giống câu thứ hai trở đi khi đang live
        times.clear()
        t0 = time.perf_counter()
        video.start_utterance_render(pcm)
        video._render_thread.join()
    open_k = min(int(getattr(video, "_last_open_k", min(4, n - 1))), n - 1)
    first = (times[open_k] - t0) * 1000
    total = times[n - 1] - t0
    fps = n / total
    # Âm thanh mở tại khung open_k (adaptive pre-buffer); khung k phải xong trước thời điểm phát của nó
    late = sum(1 for k in range(n) if times[k] > times[open_k] + k / 25)
    keys = video._select_keyframes(0, n, avatar._avg_ms_per_frame + 12.0)
    dev = devices(avatar)
    used = torch.cuda.memory_allocated() / GB if torch.cuda.is_available() else 0
    peak = torch.cuda.max_memory_reserved() / GB if torch.cuda.is_available() else 0
    enhancer = avatar.face_enhancer.backend
    video.release()
    left = torch.cuda.memory_allocated() / GB if torch.cuda.is_available() else 0
    ok = dev == {"cuda"} and fps >= 25 and late == 0 and not avatar._err_logged
    print(
        f"{'ĐẠT      ' if ok else 'KHÔNG ĐẠT'}  {avatar_id:11s} {model:10s} thiết bị={','.join(sorted(dev))} "
        f"render={fps:5.1f} FPS ({1000 / fps:4.1f} ms/khung) chờ tiếng đầu={first:4.0f} ms khung trễ={late}/{n} "
        f"khung qua model={len(keys) * 100 // n}% làm nét={enhancer} nạp={load_s:.1f}s "
        f"VRAM={used:.2f} GB (đỉnh {peak:.2f}) sau giải phóng={left:.2f} GB"
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatars", default="chinh", help="danh sách cách nhau dấu phẩy, hoặc all")
    ap.add_argument("--models", default=",".join(c.MODELS))
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    cuda = torch.cuda.is_available()
    print(f"torch {torch.__version__} | CUDA={cuda} | {torch.cuda.get_device_name(0) if cuda else 'CPU'} "
          f"| cudnn.benchmark={torch.backends.cudnn.benchmark}")
    ids = c.list_avatars() if args.avatars == "all" else args.avatars.split(",")
    results = [check(m, a, args.seconds) for m in args.models.split(",") for a in ids]
    print(f"KẾT QUẢ: {sum(results)}/{len(results)} đạt")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
