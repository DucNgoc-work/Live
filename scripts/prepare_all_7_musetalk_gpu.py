"""Dựng dữ liệu MuseTalk cho mọi nhân vật: coords_musetalk.json + musetalk/latents.pt + musetalk/mask/.

  python scripts/prepare_all_7_musetalk_gpu.py             # máy có CUDA: dựng thật, lần lượt từng nhân vật
  python scripts/prepare_all_7_musetalk_gpu.py --dry-run   # chỉ kiểm tra và in kế hoạch, không nạp model
  python scripts/prepare_all_7_musetalk_gpu.py --avatar_id minhthu tam --force

Máy không có CUDA hoặc thiếu trọng số thì tự chuyển sang dry-run và không ghi gì.
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ALL_IDS = ("chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "tam", "thu")


def main() -> int:
    ap = argparse.ArgumentParser(description="Dựng dữ liệu MuseTalk cho 7 nhân vật")
    ap.add_argument("--avatar_id", nargs="+", default=list(ALL_IDS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Dựng lại cả nhân vật đã có latents")
    args = ap.parse_args()

    from server.model_weights import resolve_musetalk_paths
    from utils.device import get_runtime_capabilities

    caps = get_runtime_capabilities()
    unet, vae_ok, whisper_ok = resolve_musetalk_paths()
    reasons = []
    if not caps["has_cuda"]:
        reasons.append("gpu_required: máy đang chạy CPU")
    if not (unet.is_file() and vae_ok and whisper_ok):
        reasons.append("missing_weights: thiếu unet.pth / VAE / Whisper")
    dry = args.dry_run or bool(reasons)
    print(f"Thiết bị: {caps['device']} {caps['gpu_name']} {caps['vram_gb']}GB | chế độ: {'dry-run' if dry else 'dựng thật'}")
    for r in reasons:
        print("  -", r)

    failed = []
    for aid in args.avatar_id:
        d = ROOT / "data" / "avatars" / aid
        n = sum(1 for _ in (d / "frames").glob("*.jpg")) if (d / "frames").is_dir() else 0
        has_src = (d / "source.mp4").is_file()
        coords, lat = (d / "coords_musetalk.json").is_file(), (d / "musetalk" / "latents.pt").is_file()
        todo = [x for x, need in (("tọa độ", not coords), ("latents + mask", args.force or not lat)) if need]
        print(f"{aid:12s} khung={n:4d} tọa độ={'có' if coords else 'chưa'} latents={'có' if lat else 'chưa'} -> cần dựng: {', '.join(todo) or 'không'}")
        if n == 0 and not has_src:
            print("             LỖI: không có frames/ lẫn source.mp4")
            failed.append(aid)
            continue
        if dry or not todo:
            continue
        t0 = time.perf_counter()
        try:
            from avatars.musetalk.genavatar import generate_avatar, generate_latents

            if not coords:
                generate_avatar("", aid)
            meta = generate_latents(aid)
            print(f"             xong {meta['frames']} latent, {meta['masks']} mặt nạ trong {time.perf_counter() - t0:.0f}s", flush=True)
        except Exception as exc:
            failed.append(aid)
            print(f"             LỖI: {exc}")
        gc.collect()
        import torch

        torch.cuda.empty_cache()
    if failed:
        print("Lỗi:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
