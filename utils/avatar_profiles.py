"""Đọc data/avatar_profiles.json: thông số dán miệng và khớp tiếng theo từng nhân vật.

Thứ tự ưu tiên: mục của nhân vật > preset mặt nạ ("presets") > "default" trong tệp > DEFAULTS bên dưới.
Preset chọn bằng "mask_preset" (natural_jaw hoặc mouth_only), ghi đè tạm bằng biến môi trường MASK_PRESET. Giá trị sai kiểu hoặc ngoài khoảng
an toàn bị bỏ qua (có ghi log), nên sửa nhầm tệp không làm hỏng việc dựng video.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from utils.logger import get_logger

logger = get_logger("AvatarProfiles")
PROFILES_PATH = Path(__file__).resolve().parent.parent / "data" / "avatar_profiles.json"

DEFAULTS = {
    "mask_preset": "natural_jaw",
    "mouth_ry_top_ratio": 0.0,  # 0 = bằng mouth_ry_ratio
    "y_top_clip": 0.58,  # mép trên của mặt nạ, luôn nằm dưới đầu mũi
    "pads": [0, 10, 0, 0],
    "mouth_cy_ratio": 0.72,
    "mouth_rx_ratio": 0.30,
    "mouth_ry_ratio": 0.16,
    "bottom_fade_start": 0.85,
    "bottom_fade_end": 0.92,
    "feather_kernel": 9,
    "color_strength": 0.30,
    "sharpen_amount": 0.45,
    # Dịch khẩu hình riêng từng model: +k miệng sớm hơn k khung (40ms), -k trễ hơn
    "wav2lip_lip_offset_frames": 0,
    "ultralight_lip_offset_frames": 0,
    "musetalk_lip_offset_frames": 0,
    "closed_reference_frame": -1,  # khung khép môi làm ảnh tham chiếu, -1 = tự chọn
    "speech_reference_frame": -1,  # khung đang nói bình thường làm ảnh tham chiếu lúc có tiếng, -1 = tự chọn
    "loop_start": -1,  # đoạn khung nền ổn định để lặp lúc nói, -1 = tự chọn
    "loop_end": -1,
}
PRESETS = {
    # Dán cả môi, khóe miệng và hàm dưới để cằm hạ theo khẩu hình
    "natural_jaw": {
        "pads": [0, 15, 0, 0], "mouth_rx_ratio": 0.40, "mouth_ry_ratio": 0.25, "mouth_ry_top_ratio": 0.15,
        "bottom_fade_start": 0.90, "bottom_fade_end": 0.98, "feather_kernel": 13,
        "color_strength": 0.20, "sharpen_amount": 0.25,
    },
    # Bản cũ: chỉ dán môi, giữ nguyên cằm gốc
    "mouth_only": {
        "pads": [0, 10, 0, 0], "mouth_rx_ratio": 0.30, "mouth_ry_ratio": 0.16, "mouth_ry_top_ratio": 0.0,
        "bottom_fade_start": 0.85, "bottom_fade_end": 0.92, "feather_kernel": 9,
        "color_strength": 0.20, "sharpen_amount": 0.45,
    },
}
_RANGES = {
    "mouth_ry_top_ratio": (0.0, 0.24),
    "closed_reference_frame": (-1, 100000),
    "speech_reference_frame": (-1, 100000),
    "loop_start": (-1, 100000),
    "loop_end": (-1, 100000),
    "y_top_clip": (0.50, 0.64),
    "mouth_cy_ratio": (0.60, 0.85),
    "mouth_rx_ratio": (0.20, 0.42),
    "mouth_ry_ratio": (0.10, 0.30),
    "bottom_fade_start": (0.75, 0.97),
    "bottom_fade_end": (0.80, 1.00),
    "feather_kernel": (7, 17),
    "color_strength": (0.0, 1.0),
    "sharpen_amount": (0.0, 1.0),
    "wav2lip_lip_offset_frames": (-8, 8),
    "musetalk_lip_offset_frames": (-8, 8),
    "ultralight_lip_offset_frames": (-8, 8),
}
_lock = threading.Lock()
_cache: tuple[float, dict] = (-1.0, {})


def _load() -> dict:
    global _cache
    try:
        mtime = PROFILES_PATH.stat().st_mtime
    except OSError:
        return {}
    with _lock:
        if _cache[0] != mtime:
            try:
                data = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("phải là một object JSON")
            except Exception as exc:
                logger.warning(f"Không đọc được {PROFILES_PATH.name} ({exc}), dùng giá trị mặc định.")
                data = {}
            _cache = (mtime, data)
        return _cache[1]


def _clean(key: str, val):
    if key == "mask_preset":
        return val if val in PRESETS else None
    if key == "pads":
        if isinstance(val, (list, tuple)) and len(val) == 4 and all(isinstance(v, (int, float)) and -50 <= v <= 80 for v in val):
            return [int(v) for v in val]
        return None
    lo, hi = _RANGES[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not lo <= val <= hi:
        return None
    if key == "feather_kernel":
        return int(val) | 1
    return int(round(val)) if key.endswith("lip_offset_frames") else float(val)


def get_profile(avatar_id: str) -> dict:
    data = _load()
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
    own = data.get(str(avatar_id or "").strip())
    base = data.get("default")
    preset = os.getenv("MASK_PRESET", "").strip().lower()
    for sec in (own, base):
        if preset not in PRESETS and isinstance(sec, dict):
            preset = sec.get("mask_preset", "")
    if preset not in PRESETS:
        preset = DEFAULTS["mask_preset"]
    custom = data.get("presets") if isinstance(data.get("presets"), dict) else {}
    for name, section in (("default", base), (preset, PRESETS[preset]), (preset, custom.get(preset)), (str(avatar_id), own)):
        if not isinstance(section, dict):
            continue
        for k, v in section.items():
            if k not in DEFAULTS:
                continue  # "note" và khóa lạ
            clean = _clean(k, v)
            if clean is None:
                logger.warning(f"avatar_profiles.json: bỏ qua {name}.{k}={v!r} (ngoài khoảng cho phép)")
            else:
                out[k] = clean
    out["mask_preset"] = preset
    if out["bottom_fade_end"] <= out["bottom_fade_start"]:
        out["bottom_fade_start"], out["bottom_fade_end"] = DEFAULTS["bottom_fade_start"], DEFAULTS["bottom_fade_end"]
    return out


def profile_signature(avatar_id: str) -> str:
    """Chuỗi ổn định để đưa vào khóa cache video."""
    return json.dumps(get_profile(avatar_id), sort_keys=True, separators=(",", ":"))
