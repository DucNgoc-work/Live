"""Tọa độ khuôn mặt, tách riêng theo model vì mỗi model cắt mặt theo một quy ước:

  coords_wav2lip.json    : cả khuôn mặt theo S3FD, [x, y, w, h], CHƯA cộng pads
  coords_ultralight.json : khung vuông từ mũi xuống cằm theo landmark PFLD, [x, y, w, h]
  coords_musetalk.json   : từ giữa sống mũi đối xứng lên trên và xuống cằm, [x, y, w, h], CHƯA cộng extra_margin

Tệp cũ vẫn đọc được: coords.json (S3FD) cho Wav2Lip/MuseTalk; coords.pkl cho Ultralight, nhưng chỉ khi
các khung thật sự vuông, vì nhiều thư mục cũ có coords.pkl chứa nhầm khung cả mặt của Wav2Lip.
"""
from __future__ import annotations

import json
import os
import pickle

COORDS_FILES = {
    "wav2lip": "coords_wav2lip.json",
    "ultralight": "coords_ultralight.json",
    "musetalk": "coords_musetalk.json",
}
LEGACY_JSON = "coords.json"
LEGACY_PKL = "coords.pkl"


def _read_json(path: str) -> list[list[int]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path}: không phải danh sách tọa độ")
    return [[int(v) for v in b] if b and len(b) == 4 else [] for b in data]


def _read_square_pkl(path: str) -> list[list[int]]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    boxes = [[int(b[0]), int(b[1]), int(b[2]) - int(b[0]), int(b[3]) - int(b[1])] for b in data if len(b) == 4]
    square = sum(1 for _, _, w, h in boxes if w > 0 and abs(h / w - 1.0) <= 0.12)
    return boxes if boxes and square >= 0.9 * len(boxes) else []


def coords_file(avatar_dir: str, model: str) -> str:
    """Đường dẫn tệp tọa độ đang có hiệu lực, hoặc '' nếu chưa có."""
    key = (model or "wav2lip").lower()
    own = os.path.join(avatar_dir, COORDS_FILES.get(key, LEGACY_JSON))
    if os.path.isfile(own):
        return own
    legacy = os.path.join(avatar_dir, LEGACY_PKL if key == "ultralight" else LEGACY_JSON)
    if not os.path.isfile(legacy):
        return ""
    if key == "ultralight":
        try:
            return legacy if _read_square_pkl(legacy) else ""
        except Exception:
            return ""
    return legacy


def load_coords(avatar_dir: str, model: str) -> tuple[list[list[int]], str]:
    """Trả về (danh sách [x, y, w, h], tệp nguồn)."""
    path = coords_file(avatar_dir, model)
    if not path:
        return [], ""
    return (_read_square_pkl(path) if path.endswith(".pkl") else _read_json(path)), path


def save_coords(avatar_dir: str, model: str, boxes: list) -> str:
    path = os.path.join(avatar_dir, COORDS_FILES[model])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([[int(v) for v in b] for b in boxes], f)
    os.replace(tmp, path)
    return path
