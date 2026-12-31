"""Chọn và nạp trọng số cho slot Wav2Lip. Loại model được nhận ra từ state_dict, không dựa vào tên file."""
from __future__ import annotations

from pathlib import Path

HD_NAMES = ("wav2lip_v2.pth", "wav2lip256.pth")
# Thứ tự ưu tiên khi config không ghim avatar.wav2lip.active_weight, giống nhau trên CPU và GPU.
# Bản 256 chậm trên CPU (khoảng 1 giây mỗi khung), nên giới hạn thời gian mỗi câu được tính theo số khung.
WEIGHT_NAMES = (*HD_NAMES, "wav2lip_gan.pth", "wav2lip.pth")


def find_weight(models_dir: str | Path = "models", active_weight: str = "") -> Path | None:
    root = Path(models_dir).resolve()
    names = ([active_weight] if active_weight else []) + list(WEIGHT_NAMES)
    for name in names:
        for base in (root, root / "wav2lip"):
            if (base / name).is_file():
                return base / name
    return None


def clean_state(raw) -> dict:
    state = raw
    if isinstance(raw, dict):
        for key in ("state_dict", "model"):
            if isinstance(raw.get(key), dict):
                state = raw[key]
                break
    if not isinstance(state, dict) or not state:
        raise ValueError("File không chứa state_dict.")
    return {str(k).replace("module.", ""): v for k, v in state.items()}


def detect_img_size(state: dict) -> int:
    """wav2lip.py (96x96) có 7 tầng mã hóa khuôn mặt, wav2lip_v2.py (256x256) có 8."""
    blocks = {k.split(".")[1] for k in state if k.startswith("face_encoder_blocks.")}
    size = {7: 96, 8: 256}.get(len(blocks))
    if size is None:
        raise ValueError(f"state_dict không khớp wav2lip.py hay wav2lip_v2.py ({len(blocks)} tầng mã hóa khuôn mặt).")
    return size


def build_model(state: dict):
    """Trả về (model đã nạp strict=True, img_size)."""
    size = detect_img_size(state)
    if size == 256:
        from avatars.wav2lip.models.wav2lip_v2 import Wav2Lip
    else:
        from avatars.wav2lip.models.wav2lip import Wav2Lip
    model = Wav2Lip()
    model.load_state_dict(state, strict=True)
    return model.eval(), size


def variant_label(name: str, size: int) -> str:
    if size == 256:
        return "256x256 HD"
    return "96x96 GAN" if "gan" in str(name).lower() else "96x96 Standard"
