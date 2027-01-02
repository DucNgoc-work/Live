"""Nơi duy nhất quyết định MuseTalk lấy trọng số ở đâu. Mỗi mục thử lần lượt các vị trí, tệp có trước được dùng."""
from __future__ import annotations

from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

# (cấu hình, trọng số, có phải V1.5 không)
UNETS = (
    ("musetalk/musetalkV15/musetalk.json", "musetalk/musetalkV15/unet.pth", True),
    ("musetalk/musetalk/musetalk.json", "musetalk/musetalk/pytorch_model.bin", False),
    ("musetalk/musetalk.json", "musetalk/pytorch_model.bin", False),
)
VAE_FILES = ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin")
WHISPER_DIRS = ("whisper", "whisper-tiny")
WHISPER_FILES = ("model.safetensors", "pytorch_model.bin")
PARSING = ("face-parse-bisent/79999_iter.pth", "face-parse-bisent/resnet18-5c106cde.pth")


def find_weights() -> dict:
    """
    {"unet", "config", "v15", "vae" (thư mục), "whisper" (thư mục), "parsing" (bool), "missing": [đường dẫn còn thiếu]}.
    BiSeNet chỉ là phần thêm nên không nằm trong missing.
    """
    out: dict = {"unet": None, "config": None, "v15": True, "vae": None, "whisper": None, "missing": []}
    for cfg, weight, v15 in UNETS:
        if (MODELS_DIR / cfg).is_file() and (MODELS_DIR / weight).is_file():
            out.update(config=MODELS_DIR / cfg, unet=MODELS_DIR / weight, v15=v15)
            break
    else:
        out["missing"] += [f"models/{p}" for p in UNETS[0][:2] if not (MODELS_DIR / p).is_file()]
    vae = MODELS_DIR / "sd-vae-ft-mse"
    if (vae / "config.json").is_file() and any((vae / f).is_file() for f in VAE_FILES):
        out["vae"] = vae
    else:
        out["missing"].append("models/sd-vae-ft-mse/ (config.json + diffusion_pytorch_model)")
    for name in WHISPER_DIRS:
        d = MODELS_DIR / name
        # Tệp tiny.pt kiểu OpenAI không dùng được, phải là bản Hugging Face có đủ cấu hình
        if all((d / f).is_file() for f in ("config.json", "preprocessor_config.json")) and any((d / f).is_file() for f in WHISPER_FILES):
            out["whisper"] = d
            break
    else:
        out["missing"].append("models/whisper-tiny/ (config.json + preprocessor_config.json + model.safetensors)")
    out["parsing"] = all((MODELS_DIR / p).is_file() for p in PARSING)
    return out
