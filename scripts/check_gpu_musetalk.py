"""Kiểm tra máy đã đủ điều kiện chạy MuseTalk chưa. Chỉ đọc, không nạp model, an toàn trên máy CPU.

  python scripts/check_gpu_musetalk.py
Mã thoát: 0 = sẵn sàng, 2 = thiếu trọng số, 3 = thiếu GPU CUDA.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MIN_VRAM_GB = 6.0
WEIGHTS = {
    "UNet MuseTalk": ["models/musetalk/musetalkV15/unet.pth", "models/musetalk/musetalk/pytorch_model.bin"],
    "Cấu hình UNet": ["models/musetalk/musetalkV15/musetalk.json", "models/musetalk/musetalk/musetalk.json"],
    "VAE": ["models/sd-vae-ft-mse/diffusion_pytorch_model.bin", "models/sd-vae-ft-mse/diffusion_pytorch_model.safetensors"],
    "Whisper": ["models/whisper/pytorch_model.bin", "models/whisper/model.safetensors"],
    "Mặt nạ mặt (BiSeNet)": ["models/face-parse-bisent/79999_iter.pth"],
}
PACKAGES = ("torch", "torchvision", "diffusers", "transformers", "accelerate", "einops", "omegaconf")


def main() -> int:
    from utils.device import get_runtime_capabilities

    caps = get_runtime_capabilities()
    print("Phần cứng:", json.dumps(caps, ensure_ascii=False))
    missing = []
    for name, options in WEIGHTS.items():
        hit = next((p for p in options if Path(p).is_file()), None)
        print(f"  [{'OK' if hit else 'THIẾU'}] {name}: {hit or options[0]}" + (f" ({Path(hit).stat().st_size / 1048576:.1f} MB)" if hit else ""))
        if not hit:
            missing.append(name)
    for pkg in PACKAGES:
        if importlib.util.find_spec(pkg) is None:
            print(f"  [THIẾU] gói Python {pkg}")
            missing.append(pkg)
    base = ROOT / "data" / "avatars"
    for d in sorted(p for p in base.iterdir() if (p / "frames").is_dir()):
        coords, lat = (d / "coords_musetalk.json").is_file(), (d / "musetalk" / "latents.pt").is_file()
        print(f"  {d.name:12s} tọa độ: {'có' if coords else 'chưa'} | latents: {'có' if lat else 'chưa'}")

    if missing:
        print("KẾT LUẬN: missing_weights, còn thiếu " + ", ".join(missing))
        return 2
    if not caps["has_cuda"]:
        print("KẾT LUẬN: gpu_required, trọng số đã đủ nhưng máy đang chạy CPU")
        return 3
    if caps["vram_gb"] < MIN_VRAM_GB:
        print(f"CẢNH BÁO: VRAM {caps['vram_gb']}GB, dưới {MIN_VRAM_GB:.0f}GB có thể tràn bộ nhớ; hãy giảm avatar.musetalk.batch_size")
    print("KẾT LUẬN: ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
