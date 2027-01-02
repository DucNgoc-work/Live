"""
Phần dùng chung của Ultralight cho suy luận, huấn luyện và kiểm định: nơi đặt trọng số, cách nạp, cách cắt ảnh và cắt âm thanh.
Huấn luyện và suy luận gọi cùng các hàm này nên không thể lệch nhau.

Mạng: avatars/ultralight/unet.py Model(6, mode="hubert")
  ảnh       [B, 6, 160, 160]  BGR 0..1 = khung nền + khung nền đã che (5,5)-(154,149)
  âm thanh  [B, 16, 32, 32]   16 bước HuBERT 50Hz x 1024, tức 8 bước trước và 8 bước sau giữa khung hình
  ra        [B, 3, 160, 160]  BGR 0..1
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from utils.device import MODEL_BUILD_LOCK
from utils.logger import get_logger

logger = get_logger("Ultralight")

ROOT = Path(__file__).resolve().parents[2]
AVATARS_DIR = ROOT / "data" / "avatars"
MODELS_DIR = ROOT / "models"
HUBERT_DIR = MODELS_DIR / "hubert-large-ls960-ft"
MANIFEST = ROOT / "data" / "ultralight_manifest.json"

AUDIO_MODE = "hubert"
IMG_SIZE = 160       # ảnh vào/ra của UNet
CROP_SIZE = 168      # khung trong coords_ultralight.json thu về 168, lấy lõi [4:164, 4:164]
HUBERT_FPS = 50
CONTEXT = 8          # số bước HuBERT mỗi bên
EDGE_PAD_16K = 3200  # 200ms lặng hai đầu câu, để khung đầu và cuối đủ ngữ cảnh
MIN_AUDIO_RESPONSE = 0.1  # dưới mức này miệng coi như không nghe theo âm thanh


# ---------- trọng số ----------

def avatar_weight_path(avatar_id: str) -> Path:
    """Chỗ chuẩn để lưu trọng số của một nhân vật."""
    return AVATARS_DIR / avatar_id / "ultralight" / "ultralight.pth"


def find_weight(avatar_id: str | None) -> Path | None:
    """Chỉ tìm trọng số của đúng nhân vật này, không bao giờ mượn của người khác."""
    if not avatar_id:
        return None
    return next((p.resolve() for p in (
        avatar_weight_path(avatar_id),
        AVATARS_DIR / avatar_id / "ultralight.pth",
        MODELS_DIR / "ultralight" / f"{avatar_id}.pth",
        MODELS_DIR / "ultralight" / avatar_id / "ultralight.pth",
    ) if p.is_file()), None)


def unwrap_checkpoint(raw: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Bóc lớp vỏ state_dict/model_state_dict/net/model và bỏ tiền tố module. của DataParallel."""
    if not isinstance(raw, dict):
        raise ValueError(f"Checkpoint phải là dict, nhận được {type(raw).__name__}.")
    key = next((k for k in ("state_dict", "model_state_dict", "net", "model") if isinstance(raw.get(k), dict)), None)
    state = raw[key] if key else raw
    meta = {k: v for k, v in raw.items() if k != key and not isinstance(v, torch.Tensor)} if key else {}
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Checkpoint không chứa bảng trọng số.")
    return state, meta


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_meta(weight: Path | str | None) -> dict[str, Any]:
    """meta.json nằm cạnh ultralight/ultralight.pth; kiểu đặt file cũ không có."""
    if not weight or Path(weight).parent.name != "ultralight" or Path(weight).name != "ultralight.pth":
        return {}
    return read_json(Path(weight).parent / "meta.json")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_ultralight_checkpoint(path: Path | str, model: torch.nn.Module | None = None, device: str = "cpu", avatar_id: str = ""):
    """Nạp strict=True rồi chạy thử một lượt. Trả về (model ở chế độ eval, meta). Sai bất kỳ điều gì thì báo lỗi."""
    from avatars.ultralight.unet import Model

    path = Path(path).resolve()
    state, meta = unwrap_checkpoint(torch.load(str(path), map_location="cpu", weights_only=True))
    for name, val in state.items():
        if val.is_floating_point() and not bool(torch.isfinite(val).all()):
            raise ValueError(f"Tham số '{name}' chứa NaN/Inf.")
    if model is None:
        with MODEL_BUILD_LOCK:
            model = Model(6, mode=AUDIO_MODE)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    with torch.inference_mode():
        out = model(torch.zeros(1, 6, IMG_SIZE, IMG_SIZE, device=device), torch.zeros(1, 2 * CONTEXT, 32, 32, device=device))
    if tuple(out.shape) != (1, 3, IMG_SIZE, IMG_SIZE) or not bool(torch.isfinite(out).all()):
        raise ValueError(f"Chạy thử cho kết quả sai: shape={tuple(out.shape)}, hữu hạn={bool(torch.isfinite(out).all())}.")
    meta = {**meta, **read_meta(path)}
    if avatar_id:
        logger.info(f"[ULTRALIGHT] avatar={avatar_id} weight={path} mode={AUDIO_MODE} img_size={IMG_SIZE} device={device}")
    return model, meta


# ---------- ảnh ----------

def crop_face(frame: np.ndarray, box_yxyx: tuple[int, int, int, int]) -> np.ndarray:
    y1, y2, x1, x2 = box_yxyx
    return cv2.resize(frame[y1:y2, x1:x2], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)[4:164, 4:164].copy()


def inner_box(box_yxyx: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Vùng của lõi 160x160 trên khung hình gốc, để dán ngược đúng chỗ."""
    y1, y2, x1, x2 = box_yxyx
    fh, fw = (y2 - y1) / CROP_SIZE, (x2 - x1) / CROP_SIZE
    return y1 + int(round(4 * fh)), y1 + int(round(164 * fh)), x1 + int(round(4 * fw)), x1 + int(round(164 * fw))


def mask_mouth(faces: torch.Tensor) -> torch.Tensor:
    """[B, 3, 160, 160] -> bản đã che vùng mũi-miệng, chỉ chừa viền."""
    out = faces.clone()
    out[:, :, 5:150, 5:155] = 0
    return out


def faces_to_tensor(faces: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(faces)).to(device).permute(0, 3, 1, 2).contiguous().float() / 255.0  # không contiguous thì tích chập chậm gấp 4 lần


# ---------- âm thanh ----------

def sentence_hubert(audio_feat, pcm_16k: np.ndarray) -> tuple[np.ndarray, int]:
    """HuBERT cho trọn một câu 16kHz float32, đã đệm lặng hai đầu. Trả về (đặc trưng [T, 1024], số bước đệm đầu)."""
    pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    pcm = np.pad(pcm, (EDGE_PAD_16K, EDGE_PAD_16K + max(0, 640 - pcm.size)))
    feat = np.asarray(audio_feat.get_hubert_from_16k_speech(pcm), dtype=np.float32)
    return feat.reshape(-1, feat.shape[-1]), EDGE_PAD_16K * HUBERT_FPS // 16000


def hubert_window(feat: np.ndarray, pad_steps: int, frame_i: int, fps: float = 25.0, shift_steps: float = 0.0) -> np.ndarray:
    """16 bước quanh giữa khung frame_i, hết tiếng thì bù 0. Ở 25fps mỗi khung đúng 2 bước."""
    left = pad_steps + int(round((frame_i + 0.5) * HUBERT_FPS / fps + shift_steps)) - CONTEXT
    out = np.zeros((2 * CONTEXT, feat.shape[1]), dtype=np.float32)
    s, e = max(0, left), min(len(feat), left + 2 * CONTEXT)
    if e > s:
        out[s - left : e - left] = feat[s:e]
    return out.reshape(2 * CONTEXT, 32, 32)


@torch.inference_mode()
def audio_response(model: torch.nn.Module, faces: torch.Tensor, windows: torch.Tensor) -> float:
    """
    Miệng nghe theo âm thanh hay chép ảnh nền: mức đổi của vùng miệng khi đổi âm thanh, chia cho mức đổi khi đổi ảnh nền.
    faces [N, 3, 160, 160], windows [N, 16, 32, 32] lấy ở N thời điểm khác nhau.
    """
    masked, k = mask_mouth(faces), max(1, len(faces) // 3)

    def mouth(ref, aud):
        return model(torch.cat([ref, masked], 1), aud)[:, :, 45:130, 35:125].float()

    base = mouth(faces, windows)
    by_audio = float((mouth(faces, windows.roll(k, 0)) - base).abs().mean())
    by_ref = float((mouth(faces.roll(k, 0), windows) - base).abs().mean())
    return by_audio / max(by_ref, 1e-6)
