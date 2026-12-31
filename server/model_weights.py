"""
Quản lý, kiểm tra (strict=True), tải lên dạng stream, sao lưu (.bak),
kích hoạt an toàn bằng lock và khôi phục trọng số chạy CPU cho LiveTalking (cổng 8030).

Chỉ quản lý đúng 3 kiến trúc có sẵn trong avatars/:
  - wav2lip      -> models/wav2lip.pth (hoặc wav2lip_v2.pth / wav2lip256.pth / wav2lip_gan.pth trong cùng slot Wav2Lip)
  - ultralight   -> data/avatars/<id>/ultralight.pth hoặc models/ultralight.pth (kèm HuBERT)
  - musetalk     -> models/musetalk/musetalkV15/unet.pth (kèm sd-vae-ft-mse & Whisper, yêu cầu GPU CUDA)
"""
from __future__ import annotations

import datetime
import hashlib
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import torch
import yaml

from avatars.wav2lip.models import HD_NAMES, build_model, find_weight, variant_label
from config import CONFIG, CONFIG_PATH
from utils.device import get_runtime_capabilities, has_cuda as _has_cuda
from utils.logger import get_logger

logger = get_logger("ModelWeights")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = (PROJECT_ROOT / "models").resolve()
AVATARS_DIR = (PROJECT_ROOT / "data" / "avatars").resolve()

ALLOWED_EXTENSIONS = {".pth", ".pt", ".onnx"}
MODEL_KEYS = ("wav2lip", "ultralight", "musetalk")
CPU_MODEL_KEYS = ("wav2lip", "ultralight")

# Lock toàn cục bảo vệ việc ghi file/đổi trọng số đồng thời với render CPU
_WEIGHT_OP_LOCK = threading.Lock()
_META_CACHE: dict[tuple[str, float, int], dict[str, Any]] = {}
_VALIDATION_CACHE: dict[tuple[str, float, int], dict[str, Any]] = {}
_WEIGHT_TAG_CACHE: dict[tuple[str, float, int], str] = {}


def sanitize_filename(name: str) -> str:
    base = Path(str(name or "").replace("\\", "/")).name
    if not base or base in (".", ".."):
        raise ValueError("Tên file trọng số không hợp lệ.")
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    clean = re.sub(r"\.{2,}", ".", clean).strip("._")
    if not clean:
        raise ValueError("Tên file trọng số sau khi chuẩn hóa bị rỗng.")
    ext = Path(clean).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Định dạng '{ext}' không được hỗ trợ. Chỉ chấp nhận: .pth, .pt, .onnx.")
    return clean


def _safe_avatar_id(avatar_id: str | None) -> str:
    raw = str(avatar_id or "").strip()
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", raw)
    return clean


def _clear_all_caches() -> None:
    _META_CACHE.clear()
    _VALIDATION_CACHE.clear()
    _WEIGHT_TAG_CACHE.clear()
    try:
        import avatars as _av_pkg
        if hasattr(_av_pkg, "_UL_VALIDATION_CACHE"):
            _av_pkg._UL_VALIDATION_CACHE.clear()
    except Exception:
        pass
    try:
        import server.webrtc as _sw
        if hasattr(_sw, "_PREWARMED_AVATARS"):
            _sw._PREWARMED_AVATARS.clear()
    except Exception:
        pass


def _get_render_lock():
    try:
        from server.muxed_renderer import _GLOBAL_RENDER_LOCK
        return _GLOBAL_RENDER_LOCK
    except Exception:
        return threading.Lock()


def _sha256_short(path: Path, length: int = 12, full: bool = True) -> str:
    h = hashlib.sha256()
    size = path.stat().st_size
    with open(path, "rb") as f:
        if full or size <= 128 * 1024 * 1024:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        else:
            # File phụ trợ > 128MB (vd viXTTS 1.8GB / HuBERT 1.2GB): băm nhanh đầu + giữa + cuối + kích thước
            h.update(str(size).encode("utf-8"))
            h.update(f.read(2 * 1024 * 1024))
            f.seek(size // 2)
            h.update(f.read(2 * 1024 * 1024))
            f.seek(max(0, size - 2 * 1024 * 1024))
            h.update(f.read(2 * 1024 * 1024))
    return h.hexdigest()[:length]


def get_file_meta(path: Path, full_hash: bool = True) -> dict[str, Any]:
    resolved = path.resolve()
    bak_path = Path(str(resolved) + ".bak")
    if not resolved.is_file():
        return {
            "exists": False,
            "file_name": resolved.name,
            "file_path": _rel_posix(resolved),
            "size_mb": 0.0,
            "updated_at": "",
            "sha256": "",
            "has_backup": bak_path.is_file(),
        }
    st = resolved.stat()
    key = (str(resolved), float(st.st_mtime), int(st.st_size))
    cached = _META_CACHE.get(key)
    if cached is not None:
        out = dict(cached)
        out["has_backup"] = bak_path.is_file()
        return out
    dt = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    meta = {
        "exists": True,
        "file_name": resolved.name,
        "file_path": _rel_posix(resolved),
        "size_mb": round(st.st_size / (1024 * 1024), 2),
        "updated_at": dt,
        "sha256": _sha256_short(resolved, 12, full=full_hash),
        "has_backup": bak_path.is_file(),
    }
    _META_CACHE[key] = meta
    return dict(meta)


def _rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except Exception:
        return path.resolve().as_posix()


def resolve_wav2lip_weight_path(use_pin: bool = True) -> Path:
    """Trọng số cho slot Wav2Lip: active_weight trong config (nếu use_pin), rồi theo thứ tự WEIGHT_NAMES."""
    w2l_cfg = (CONFIG.get("avatar", {}) or {}).get("wav2lip", {}) or {}
    pin = str(w2l_cfg.get("active_weight") or "").strip() if use_pin else ""
    return find_weight(MODELS_DIR, pin) or (MODELS_DIR / "wav2lip.pth").resolve()


def resolve_musetalk_paths() -> tuple[Path, bool, bool]:
    """Trả về (unet_path, vae_ok, whisper_ok)."""
    v15 = (MODELS_DIR / "musetalk" / "musetalkV15" / "unet.pth").resolve()
    v10 = (MODELS_DIR / "musetalk" / "musetalk" / "pytorch_model.bin").resolve()
    unet_p = v15 if v15.is_file() else (v10 if v10.is_file() else v15)
    vae_ok = (
        (MODELS_DIR / "sd-vae-ft-mse" / "diffusion_pytorch_model.bin").is_file()
        or (MODELS_DIR / "sd-vae-ft-mse" / "diffusion_pytorch_model.safetensors").is_file()
    )
    whisper_ok = (
        (MODELS_DIR / "whisper" / "pytorch_model.bin").is_file()
        or (MODELS_DIR / "whisper" / "model.safetensors").is_file()
    )
    return unet_p, vae_ok, whisper_ok


def validate_musetalk_weight(path: Path) -> dict[str, Any]:
    """Kiểm tra nhanh file trọng số MuseTalk UNet có hợp lệ (không đọc tràn RAM trên CPU)."""
    resolved = path.resolve()
    if not resolved.is_file():
        return {"ok": False, "status": "missing_weights", "error": f"Không tìm thấy {resolved.name}."}
    if resolved.stat().st_size < 1024 * 1024:
        return {"ok": False, "status": "invalid_weights", "error": "File trọng số MuseTalk quá nhỏ."}
    try:
        import zipfile
        if not zipfile.is_zipfile(str(resolved)):
            return {"ok": False, "status": "invalid_weights", "error": "File trọng số MuseTalk không đúng định dạng PyTorch (.pth/.pt)."}
        return {"ok": True, "status": "ready", "error": ""}
    except Exception as exc:
        return {"ok": False, "status": "invalid_weights", "error": f"Không đọc được file MuseTalk: {exc}"}


def resolve_ultralight_weight_path(avatar_id: str | None = None) -> tuple[Path | None, str]:
    aid = _safe_avatar_id(avatar_id)
    if aid:
        for p in (
            AVATARS_DIR / aid / "ultralight.pth",
            MODELS_DIR / "ultralight" / f"{aid}.pth",
            MODELS_DIR / "ultralight" / aid / "ultralight.pth",
        ):
            if p.is_file():
                return p.resolve(), "avatar"
    shared = MODELS_DIR / "ultralight.pth"
    if shared.is_file():
        return shared.resolve(), "shared"
    return None, "none"


def resolve_upload_dest(target: str, filename: str, avatar_id: str | None = None) -> tuple[str, Path]:
    """Xác định đích lưu an toàn tuyệt đối (Path.resolve) theo target."""
    t = str(target or "").strip().lower()
    clean_name = sanitize_filename(filename)
    ext = Path(clean_name).suffix.lower()

    if t in ("wav2lip", "wav2lip_gan"):
        if ext not in (".pth", ".pt"):
            raise ValueError("Trọng số Wav2Lip phải có đuôi .pth hoặc .pt.")
        if clean_name.lower() == "wav2lip_gan.pth" or t == "wav2lip_gan":
            return "wav2lip", (MODELS_DIR / "wav2lip_gan.pth").resolve()
        if clean_name.lower() in HD_NAMES:
            return "wav2lip", (MODELS_DIR / clean_name.lower()).resolve()
        return "wav2lip", (MODELS_DIR / "wav2lip.pth").resolve()
    if t == "ultralight":
        if ext not in (".pth", ".pt"):
            raise ValueError("Trọng số Ultralight phải có đuôi .pth hoặc .pt.")
        aid = _safe_avatar_id(avatar_id)
        if aid:
            dest_dir = (AVATARS_DIR / aid).resolve()
            if not dest_dir.is_dir():
                raise ValueError(f"Không tìm thấy thư mục nhân vật '{aid}'.")
            return "ultralight", (dest_dir / "ultralight.pth").resolve()
        return "ultralight", (MODELS_DIR / "ultralight.pth").resolve()
    if t == "musetalk":
        if ext not in (".pth", ".pt", ".bin"):
            raise ValueError("Trọng số MuseTalk phải có đuôi .pth hoặc .pt.")
        return "musetalk", (MODELS_DIR / "musetalk" / "musetalkV15" / "unet.pth").resolve()
    if t in ("onnx", "scrfd_onnx"):
        if ext != ".onnx":
            raise ValueError("File ONNX phải có đuôi .onnx.")
        if t == "scrfd_onnx" or clean_name.lower() == "scrfd_2.5g_kps.onnx":
            return "onnx", (MODELS_DIR / "scrfd_2.5g_kps.onnx").resolve()
        return "onnx", (MODELS_DIR / clean_name).resolve()
    raise ValueError(f"Đích tải lên '{target}' không hợp lệ. Chọn: wav2lip, ultralight, musetalk, hoặc onnx.")


def _extract_state_dict(raw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    meta: dict[str, Any] = {}
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        meta = {k: v for k, v in raw.items() if k != "state_dict"}
        state = raw["state_dict"]
    elif isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        meta = {k: v for k, v in raw.items() if k != "model"}
        state = raw["model"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise ValueError(f"Cấu trúc checkpoint không hợp lệ ({type(raw).__name__}).")
    clean = {str(k).replace("module.", ""): v for k, v in state.items()}
    if not clean:
        raise ValueError("state_dict rỗng.")
    return clean, meta


def _check_tensors_finite(state: dict[str, Any]) -> None:
    for k, v in state.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if not bool(torch.isfinite(v).all()):
                raise ValueError(f"Tensor '{k}' chứa giá trị NaN hoặc Inf!")


def validate_wav2lip_weight(path: Path, force: bool = False) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        return {"ok": False, "status": "missing_weights", "error": f"Không tìm thấy file {resolved.name}."}
    st = resolved.stat()
    cache_key = (f"w2l:{resolved}", float(st.st_mtime), int(st.st_size))
    if not force and cache_key in _VALIDATION_CACHE:
        return dict(_VALIDATION_CACHE[cache_key])

    try:

        raw = torch.load(str(resolved), map_location="cpu", weights_only=True)
        clean, _ = _extract_state_dict(raw)
        _check_tensors_finite(clean)

        model, size = build_model(clean)

        mel = torch.zeros((1, 1, 80, 16), dtype=torch.float32)
        img = torch.zeros((1, 6, size, size), dtype=torch.float32)
        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(mel, img)
            cpu_ms = (time.perf_counter() - t0) * 1000.0

        if tuple(out.shape) != (1, 3, size, size):
            raise ValueError(f"Output shape không khớp: {tuple(out.shape)} != (1, 3, {size}, {size}).")
        if not bool(torch.isfinite(out).all()):
            raise ValueError("Output forward pass chứa NaN hoặc Inf.")
        omin = float(out.min().item())
        omax = float(out.max().item())
        if omin < -1e-4 or omax > 1.0 + 1e-4:
            raise ValueError(f"Output ngoài miền [0, 1]: [{omin:.4f}, {omax:.4f}].")

        res = {
            "ok": True,
            "status": "ready",
            "variant": variant_label(resolved.name, size),
            "img_size": size,
            "num_tensors": len(clean),
            "output_shape": list(out.shape),
            "out_range": [round(omin, 4), round(omax, 4)],
            "cpu_ms": round(cpu_ms, 2),
            "error": "",
        }
    except Exception as exc:
        res = {"ok": False, "status": "invalid_weights", "error": f"Trọng số Wav2Lip không hợp lệ: {exc}"}

    if not force:
        _VALIDATION_CACHE[cache_key] = res
    return dict(res)


def validate_ultralight_weight(path: Path, force: bool = False) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        return {"ok": False, "status": "missing_weights", "error": f"Không tìm thấy file {resolved.name}."}
    st = resolved.stat()
    cache_key = (f"ul:{resolved}", float(st.st_mtime), int(st.st_size))
    if not force and cache_key in _VALIDATION_CACHE:
        return dict(_VALIDATION_CACHE[cache_key])

    try:
        from avatars.ultralight.unet import Model as UltralightUNet

        raw = torch.load(str(resolved), map_location="cpu", weights_only=True)
        clean, meta = _extract_state_dict(raw)
        _check_tensors_finite(clean)

        model = UltralightUNet(6, mode="hubert").eval()
        model.load_state_dict(clean, strict=True)

        img = torch.zeros((1, 6, 160, 160), dtype=torch.float32)
        aud = torch.zeros((1, 16, 32, 32), dtype=torch.float32)
        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(img, aud)
            cpu_ms = (time.perf_counter() - t0) * 1000.0

        if tuple(out.shape) != (1, 3, 160, 160):
            raise ValueError(f"Output shape không khớp: {tuple(out.shape)} != (1, 3, 160, 160).")
        if not bool(torch.isfinite(out).all()):
            raise ValueError("Output forward pass chứa NaN hoặc Inf.")
        omin = float(out.min().item())
        omax = float(out.max().item())
        if omin < -1e-4 or omax > 1.0 + 1e-4:
            raise ValueError(f"Output ngoài miền [0, 1]: [{omin:.4f}, {omax:.4f}].")

        epochs = meta.get("epochs")
        epochs_int = int(epochs) if epochs is not None else None
        res = {
            "ok": True,
            "status": "ready",
            "epochs": epochs_int,
            "best_loss": float(meta["best_loss"]) if meta.get("best_loss") is not None else None,
            "coord_mode": str(meta.get("coord_mode") or ""),
            "num_tensors": len(clean),
            "output_shape": list(out.shape),
            "out_range": [round(omin, 4), round(omax, 4)],
            "cpu_ms": round(cpu_ms, 2),
            "error": "",
        }
    except Exception as exc:
        res = {"ok": False, "status": "invalid_weights", "error": f"Trọng số Ultralight không hợp lệ: {exc}"}

    if not force:
        _VALIDATION_CACHE[cache_key] = res
    return dict(res)


def ultralight_undertrained(val: dict[str, Any]) -> str:
    """Lý do không cho chọn checkpoint nạp được nhưng train dở: ảnh ra gần như một mảng xám. Rỗng = dùng được."""
    ep, loss = val.get("epochs"), val.get("best_loss")
    if val.get("ok") and ep is not None and ep < 30 and loss is not None and loss > 0.08:
        return f"Mới train {ep} epoch, miệng còn xám; cần train thêm rồi thay file"
    return ""


def validate_onnx_weight(path: Path, force: bool = False) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        return {"ok": False, "status": "missing_weights", "error": f"Không tìm thấy file {resolved.name}."}
    st = resolved.stat()
    cache_key = (f"onnx:{resolved}", float(st.st_mtime), int(st.st_size))
    if not force and cache_key in _VALIDATION_CACHE:
        return dict(_VALIDATION_CACHE[cache_key])

    try:
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
            inputs = [{"name": i.name, "shape": i.shape} for i in sess.get_inputs()]
            outputs = [{"name": o.name, "shape": o.shape} for o in sess.get_outputs()]
            res = {"ok": True, "status": "ready", "backend": "onnxruntime", "inputs": inputs, "outputs": outputs, "error": ""}
        except ImportError:
            net = cv2.dnn.readNetFromONNX(str(resolved))
            if net.empty():
                raise ValueError("cv2.dnn.readNetFromONNX trả về mạng rỗng.")
            res = {"ok": True, "status": "ready", "backend": "opencv_dnn", "inputs": [], "outputs": [], "error": ""}
    except Exception as exc:
        res = {"ok": False, "status": "invalid_weights", "error": f"File ONNX không hợp lệ: {exc}"}

    if not force:
        _VALIDATION_CACHE[cache_key] = res
    return dict(res)


def get_avatar_weight_tag(avatar: Any) -> str:
    """Trả về chuỗi định danh '<basename>@<sha256[:8]>' để gắn vào khóa băm mp4_cache."""
    ckpt = str(getattr(avatar, "checkpoint_path", "") or "").strip()
    model_name = str(getattr(avatar, "model_name", "wav2lip") or "wav2lip").strip().lower()
    if not ckpt:
        return model_name
    p = Path(ckpt).resolve()
    if not p.is_file():
        return f"{p.name or model_name}@missing"
    st = p.stat()
    key = (str(p), float(st.st_mtime), int(st.st_size))
    cached = _WEIGHT_TAG_CACHE.get(key)
    if cached:
        return cached
    tag = f"{p.name}@{_sha256_short(p, 8)}"
    _WEIGHT_TAG_CACHE[key] = tag
    return tag


def _list_avatar_ids() -> list[str]:
    if not AVATARS_DIR.is_dir():
        return []
    return sorted(
        d.name for d in AVATARS_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )


def get_cpu_model_info(avatar_id: str | None = None) -> dict[str, dict[str, Any]]:
    """Trả về trạng thái trung thực của đúng 3 kiến trúc: wav2lip, ultralight, musetalk (label sạch không ngoặc)."""
    aid = _safe_avatar_id(avatar_id) or str((CONFIG.get("avatar", {}) or {}).get("default_id") or "minhthu")
    hubert_ok = (MODELS_DIR / "hubert-large-ls960-ft" / "pytorch_model.bin").is_file()

    # 1. wav2lip (gồm wav2lip.pth / wav2lip_gan.pth / wav2lip256.pth trong cùng 1 slot)
    w2l_p = resolve_wav2lip_weight_path()
    w2l_meta = get_file_meta(w2l_p)
    w2l_val = validate_wav2lip_weight(w2l_p) if w2l_meta["exists"] else {"ok": False, "status": "missing_weights", "error": ""}
    w2l_hint = "" if w2l_val.get("ok") else (
        "Trọng số không hợp lệ" if w2l_meta["exists"] else "Chưa có file trọng số models/wav2lip.pth"
    )

    # 2. ultralight (theo avatar hoặc shared)
    ul_p, ul_src = resolve_ultralight_weight_path(aid)
    if ul_p is not None and hubert_ok:
        ul_meta = get_file_meta(ul_p)
        ul_val = validate_ultralight_weight(ul_p)
        if ul_val.get("ok"):
            ep = ul_val.get("epochs")
            ul_hint = ultralight_undertrained(ul_val)
            if ul_hint:
                ul_val.update(ok=False, status="undertrained")
            elif ep is not None and ep < 30:
                ul_hint = f"Bản thử nghiệm {ep} epoch"
        else:
            ul_hint = "Trọng số không hợp lệ"
    elif not hubert_ok:
        ul_meta = get_file_meta(MODELS_DIR / "ultralight.pth")
        ul_val = {"ok": False, "status": "missing_weights", "error": "Thiếu models/hubert-large-ls960-ft/pytorch_model.bin."}
        ul_hint = "Thiếu HuBERT (models/hubert-large-ls960-ft/pytorch_model.bin)"
    else:
        ul_meta = get_file_meta(AVATARS_DIR / aid / "ultralight.pth")
        ul_val = {"ok": False, "status": "missing_weights", "error": ""}
        ul_hint = f"Chưa có file trọng số data/avatars/{aid}/ultralight.pth"

    # 3. musetalk (yêu cầu trọng số + GPU CUDA)
    mt_unet, mt_vae_ok, mt_whisper_ok = resolve_musetalk_paths()
    mt_meta = get_file_meta(mt_unet, full_hash=False)
    mt_weights_ok = mt_meta["exists"] and mt_vae_ok and mt_whisper_ok
    has_cuda = _has_cuda()
    if not mt_weights_ok:
        mt_status = "missing_weights"
        mt_avail = False
        mt_hint = "Chưa đủ trọng số MuseTalk (unet.pth / VAE / Whisper)"
    elif not has_cuda:
        mt_status = "gpu_required"
        mt_avail = False
        mt_hint = "Cần GPU CUDA để chạy MuseTalk (máy hiện tại đang chạy CPU)"
    else:
        mt_status = "ready"
        mt_avail = True
        mt_hint = ""

    return {
        "wav2lip": {
            "key": "wav2lip",
            "available": bool(w2l_val.get("ok")),
            "status": str(w2l_val.get("status") or "missing_weights"),
            "label": "Wav2Lip",
            "hint": w2l_hint,
            "variant": str(w2l_val.get("variant") or "96x96 Standard"),
            "cpu_ms": w2l_val.get("cpu_ms"),
            "error": str(w2l_val.get("error") or ""),
            **w2l_meta,
        },
        "ultralight": {
            "key": "ultralight",
            "available": bool(ul_val.get("ok")),
            "status": str(ul_val.get("status") or "missing_weights"),
            "label": "Ultralight",
            "hint": ul_hint,
            "source": ul_src,
            "epochs": ul_val.get("epochs"),
            "cpu_ms": ul_val.get("cpu_ms"),
            "error": str(ul_val.get("error") or ""),
            "checkpoint": ul_meta.get("file_path", "") if ul_meta.get("exists") else "",
            **ul_meta,
        },
        "musetalk": {
            "key": "musetalk",
            "available": mt_avail,
            "status": mt_status,
            "label": "MuseTalk",
            "hint": mt_hint,
            "vae_ok": mt_vae_ok,
            "whisper_ok": mt_whisper_ok,
            "cuda_available": has_cuda,
            "cpu_ms": None,
            "error": "",
            **mt_meta,
        },
    }


def get_models_status(avatar_id: str | None = None) -> dict[str, Any]:
    """Dữ liệu đầy đủ cho GET /api/models/status (đúng 3 kiến trúc: wav2lip, ultralight, musetalk)."""
    avatar_cfg = CONFIG.get("avatar", {}) or {}
    default_id = _safe_avatar_id(avatar_id) or str(avatar_cfg.get("default_id") or "minhthu")
    active_model = str(avatar_cfg.get("model") or "wav2lip").strip().lower()
    if active_model not in MODEL_KEYS:
        active_model = "wav2lip"

    models_map = get_cpu_model_info(default_id)
    from utils.face_enhancer import status as enhancer_status

    enhancer = enhancer_status()

    # Quét trạng thái ultralight cho toàn bộ nhân vật
    hubert_path = MODELS_DIR / "hubert-large-ls960-ft" / "pytorch_model.bin"
    hubert_ok = hubert_path.is_file()
    ul_avatars: dict[str, dict[str, Any]] = {}
    for aid in _list_avatar_ids():
        p, src = resolve_ultralight_weight_path(aid)
        if p is not None:
            meta = get_file_meta(p)
            val = validate_ultralight_weight(p) if hubert_ok else {"ok": False, "status": "missing_weights", "error": "Thiếu HuBERT"}
            weak = ultralight_undertrained(val)
            if weak:
                val.update(ok=False, status="undertrained", error=weak)
            ul_avatars[aid] = {
                "avatar_id": aid,
                "available": bool(val.get("ok")),
                "status": str(val.get("status") or "missing_weights"),
                "source": src,
                "epochs": val.get("epochs"),
                "cpu_ms": val.get("cpu_ms"),
                "error": str(val.get("error") or ""),
                **meta,
            }
        else:
            ul_avatars[aid] = {
                "avatar_id": aid,
                "available": False,
                "status": "missing_weights",
                "source": "none",
                "epochs": None,
                "cpu_ms": None,
                "error": "",
                "exists": False,
                "file_name": "ultralight.pth",
                "file_path": f"data/avatars/{aid}/ultralight.pth",
                "size_mb": 0.0,
                "updated_at": "",
                "sha256": "",
                "has_backup": (AVATARS_DIR / aid / "ultralight.pth.bak").is_file(),
            }
        ul_avatars[aid]["coords_ready"] = (AVATARS_DIR / aid / "coords_ultralight.json").is_file()
        ul_avatars[aid]["ultralight_ready"] = bool(ul_avatars[aid]["available"])
    models_map["ultralight"]["avatars"] = ul_avatars
    models_map["wav2lip"]["avatars"] = {
        aid: {
            "coords_ready": (AVATARS_DIR / aid / "coords_wav2lip.json").is_file(),
            "masks_ready": (AVATARS_DIR / aid / "mouth_masks.npz").is_file(),
        }
        for aid in _list_avatar_ids()
    }
    models_map["musetalk"]["avatars"] = {
        aid: {
            "coords_ready": (AVATARS_DIR / aid / "coords_musetalk.json").is_file(),
            "latents_ready": (AVATARS_DIR / aid / "musetalk" / "latents.pt").is_file(),
        }
        for aid in _list_avatar_ids()
    }

    # Các trọng số phụ trợ CPU (chỉ đọc trạng thái, băm nhanh file >128MB để API không nghẽn)
    vx_model = MODELS_DIR / "vixtts" / "model.pth"
    vx_cfg = MODELS_DIR / "vixtts" / "config.json"
    vx_vocab = MODELS_DIR / "vixtts" / "vocab.json"
    vx_meta = get_file_meta(vx_model, full_hash=False)
    vx_ok = vx_model.is_file() and vx_cfg.is_file() and vx_vocab.is_file()
    try:
        from tts.local_vixtts import get_status as _vx_status
        vx_runtime = _vx_status()
    except Exception:
        vx_runtime = {}

    s3fd_p = MODELS_DIR / "s3fd.pth"
    s3fd_meta = get_file_meta(s3fd_p, full_hash=False)

    scrfd_p = MODELS_DIR / "scrfd_2.5g_kps.onnx"
    scrfd_meta = get_file_meta(scrfd_p, full_hash=True)
    scrfd_val = validate_onnx_weight(scrfd_p) if scrfd_meta["exists"] else {"ok": False, "status": "missing_weights", "error": ""}

    hubert_meta = get_file_meta(hubert_path, full_hash=False)

    active_info = models_map.get(active_model) or models_map["wav2lip"]
    return {
        "status": "ok",
        "cpu_only": not _has_cuda(),
        "runtime": get_runtime_capabilities(),
        "default_avatar_id": default_id,
        "active_model": active_model,
        "active_weight": active_info.get("file_name") or "",
        "active_sha256": active_info.get("sha256") or "",
        "weight_file": str((models_map.get(active_model) or {}).get("file_path") or ""),
        "enhancer_name": enhancer["enhancer_name"] or "off",
        "enhance_mode": enhancer["enhance_mode"],
        "enhancer": enhancer,
        "models": models_map,
        "models_list": [models_map[k] for k in MODEL_KEYS],
        "support_weights": {
            "vixtts": {
                "name": "viXTTS (Giọng thật in-process)",
                "status": "ready" if vx_ok else "missing_weights",
                "config_exists": vx_cfg.is_file(),
                "vocab_exists": vx_vocab.is_file(),
                "runtime_ready": bool(vx_runtime.get("ready")),
                "mode": "in_process",
                **vx_meta,
            },
            "s3fd": {
                "name": "S3FD (Dò mặt)",
                "status": "ready" if s3fd_meta["exists"] else "missing_weights",
                **s3fd_meta,
            },
            "scrfd_onnx": {
                "name": "SCRFD ONNX (Landmark 5 điểm)",
                "status": str(scrfd_val.get("status") or "missing_weights"),
                "backend": scrfd_val.get("backend", ""),
                "error": str(scrfd_val.get("error") or ""),
                **scrfd_meta,
            },
            "hubert": {
                "name": "HuBERT Large (Đặc trưng âm thanh Ultralight)",
                "status": "ready" if hubert_ok else "missing_weights",
                **hubert_meta,
            },
        },
    }


def _persist_config_atomic() -> None:
    cfg_path = Path(CONFIG_PATH).resolve()
    tmp_path = Path(str(cfg_path) + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(CONFIG, f, allow_unicode=True, sort_keys=False)
    os.replace(tmp_path, cfg_path)


def set_enhance_mode_sync(mode: str) -> dict[str, Any]:
    """Đổi avatar.enhance_mode trong config.yaml. Không đổi được khi biến môi trường ENHANCE_MODE đang ghi đè."""
    from utils import face_enhancer as fe

    val = str(mode or "").strip().lower()
    if val not in fe.MODES:
        raise ValueError(f"ENHANCE_MODE phải là một trong: {', '.join(fe.MODES)}.")
    if os.getenv("ENHANCE_MODE", "").strip().lower() in fe.MODES:
        raise ValueError("ENHANCE_MODE đang được đặt trong biến môi trường, hãy sửa ở .env rồi khởi động lại.")
    if val in ("fast", "sharp") and fe.find_enhancer(val) is None:
        raise ValueError("Chưa có tệp làm nét. Chép GPEN-BFR-256.onnx vào models/enhancers/ trước.")
    CONFIG.setdefault("avatar", {})["enhance_mode"] = val
    _persist_config_atomic()
    return {"status": "ok", **fe.status()}


def commit_uploaded_weight_sync(tmp_path: Path, target: str, dest_path: Path) -> dict[str, Any]:
    """Kiểm tra strict=True trên CPU từ file .tmp, lỗi phải xóa .tmp; hợp lệ mới sao lưu .bak và kích hoạt."""
    tmp_p = tmp_path.resolve()
    dest_p = dest_path.resolve()
    t = str(target or "").strip().lower()
    if not tmp_p.is_file() or tmp_p.stat().st_size < 1024:
        if tmp_p.is_file():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise ValueError("File tải lên quá nhỏ hoặc rỗng, đã hủy và giữ nguyên bản cũ.")

    try:
        if t == "wav2lip":
            val = validate_wav2lip_weight(tmp_p, force=True)
        elif t == "ultralight":
            val = validate_ultralight_weight(tmp_p, force=True)
        elif t == "musetalk":
            val = validate_musetalk_weight(tmp_p)
        elif t in ("onnx", "scrfd_onnx"):
            val = validate_onnx_weight(tmp_p, force=True)
        else:
            raise ValueError(f"Target không hợp lệ: {target}")

        if not val.get("ok"):
            raise ValueError(str(val.get("error") or "Trọng số không vượt qua kiểm tra strict=True trên CPU."))
        if t == "wav2lip":
            # Đặt đúng tên theo loại model thật trong file, để bản 256 không ghi đè bản 96
            if val["img_size"] == 256 and dest_p.name not in HD_NAMES:
                dest_p = dest_p.with_name(HD_NAMES[0])
            elif val["img_size"] == 96 and dest_p.name in HD_NAMES:
                raise ValueError("File này là bản 96x96, không phải bản 256x256. Hãy đổi tên thành wav2lip.pth hoặc wav2lip_gan.pth rồi tải lại.")
    except Exception:
        if tmp_p.is_file():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise

    bak_p = Path(str(dest_p) + ".bak")
    backed_up = False
    render_lock = _get_render_lock()
    with _WEIGHT_OP_LOCK, render_lock:
        dest_p.parent.mkdir(parents=True, exist_ok=True)
        if dest_p.is_file():
            shutil.copy2(str(dest_p), str(bak_p))
            backed_up = True
        os.replace(str(tmp_p), str(dest_p))
        if t == "wav2lip":
            CONFIG.setdefault("avatar", {}).setdefault("wav2lip", {})["active_weight"] = dest_p.name
            _persist_config_atomic()
        _clear_all_caches()

    logger.info(f"[ModelWeights] Đã nạp & xác thực trọng số {t} -> {_rel_posix(dest_p)} (bak={backed_up}, cpu_ms={val.get('cpu_ms')})")
    return {
        "status": "ok",
        "target": t,
        "file_path": _rel_posix(dest_p),
        "file_name": dest_p.name,
        "backed_up": backed_up,
        "validation": val,
        "models_status": get_models_status(),
    }


def _hot_swap_active_sessions(model_key: str, avatar_id: str | None = None, apply_all: bool = False) -> int:
    """Đổi avatar instance nóng trong các phiên đang mở dưới khóa render (không restart server)."""
    from avatars import create_avatar
    from server.session_manager import session_manager

    swapped = 0
    for sess in session_manager.list_sessions():
        sid = sess.get("session_id") or sess.get("sid")
        s_aid = str(sess.get("avatar_id") or "").strip()
        if not apply_all and avatar_id and s_aid != avatar_id:
            continue
        vtrack = sess.get("video_track")
        if vtrack is None:
            continue
        fps = int(getattr(vtrack, "fps", 25) or 25)
        vpath = str(getattr(vtrack, "video_path", "") or "")
        try:
            new_av = create_avatar(model=model_key, avatar_id=s_aid, video_path=vpath or None, fps=fps, strict=True)
            vtrack.avatar = new_av
            if hasattr(vtrack, "model"):
                vtrack.model = model_key
            sess["model"] = model_key
            sess["requested_model"] = model_key
            swapped += 1
        except Exception as exc:
            logger.warning(f"[ModelWeights] Không thể hot-swap session {sid} ({s_aid} -> {model_key}): {exc}")
    return swapped


def activate_model_sync(model_key: str, avatar_id: str | None = None, apply_all: bool = False) -> dict[str, Any]:
    """Chuyển đổi model an toàn bằng lock; KHÔNG fallback âm thầm nếu thiếu trọng số hoặc thiếu GPU."""
    key = str(model_key or "").strip().lower()
    if key not in MODEL_KEYS:
        raise ValueError(f"Model '{key}' không hợp lệ. Chỉ hỗ trợ: wav2lip, ultralight, musetalk.")

    aid = _safe_avatar_id(avatar_id) or str((CONFIG.get("avatar", {}) or {}).get("default_id") or "minhthu")
    if key == "musetalk":
        if not _has_cuda():
            raise ValueError("MuseTalk yêu cầu GPU CUDA, không thể kích hoạt trên máy CPU.")
        wpath, vae_ok, whisper_ok = resolve_musetalk_paths()
        if not (wpath.is_file() and vae_ok and whisper_ok):
            raise ValueError("Chưa đủ trọng số MuseTalk (unet.pth / VAE / Whisper).")
        val = validate_musetalk_weight(wpath)
        if not val.get("ok"):
            raise ValueError(f"Không thể kích hoạt 'musetalk': {val.get('error')}")
    elif key == "wav2lip":
        wpath = resolve_wav2lip_weight_path(use_pin=False)
        val = validate_wav2lip_weight(wpath)
        if not val.get("ok"):
            raise ValueError(
                f"Không thể kích hoạt 'wav2lip': {val.get('error') or f'Chưa có file {wpath.name} hợp lệ.'}"
            )
    else:
        hubert_ok = (MODELS_DIR / "hubert-large-ls960-ft" / "pytorch_model.bin").is_file()
        if not hubert_ok:
            raise ValueError("Không thể kích hoạt 'ultralight': thiếu models/hubert-large-ls960-ft/pytorch_model.bin.")
        wpath, _ = resolve_ultralight_weight_path(aid)
        if wpath is None:
            raise ValueError(f"Không thể kích hoạt 'ultralight': nhân vật '{aid}' chưa có file ultralight.pth.")
        val = validate_ultralight_weight(wpath)
        if not val.get("ok"):
            raise ValueError(f"Không thể kích hoạt 'ultralight': {val.get('error')}")
        if ultralight_undertrained(val):
            raise ValueError(f"Không thể kích hoạt 'ultralight': {ultralight_undertrained(val)}.")

    render_lock = _get_render_lock()
    swapped = 0
    with _WEIGHT_OP_LOCK, render_lock:
        av_cfg = CONFIG.setdefault("avatar", {})
        av_cfg["model"] = key
        w2l_cfg = av_cfg.setdefault("wav2lip", {})
        if key == "wav2lip":
            w2l_cfg["active_weight"] = ""  # bỏ ghim, luôn dùng bản tốt nhất đang có
            w2l_cfg["prefer_gan"] = ("gan" in wpath.name.lower())
            av_cfg["img_size"] = int(val["img_size"])
        elif key == "ultralight":
            av_cfg["img_size"] = 160
        else:
            av_cfg["img_size"] = 256
        _persist_config_atomic()

        # Cập nhật bảng avatars trong admin.db
        try:
            from server.admin_db import list_avatars, upsert_avatar
            rows = list_avatars()
            for r in rows:
                r_aid = str(r.get("avatar_id") or "")
                if apply_all:
                    if key == "ultralight":
                        p_check, _ = resolve_ultralight_weight_path(r_aid)
                        if p_check is None or not validate_ultralight_weight(p_check).get("ok"):
                            continue
                    upsert_avatar(r_aid, str(r.get("name") or r_aid), model=key, img_size=int(av_cfg["img_size"]), description=str(r.get("description") or ""))
                elif r_aid == aid:
                    upsert_avatar(r_aid, str(r.get("name") or r_aid), model=key, img_size=int(av_cfg["img_size"]), description=str(r.get("description") or ""))
        except Exception as exc:
            logger.warning(f"[ModelWeights] Không cập nhật được admin.db: {exc}")

        _clear_all_caches()
        swapped = _hot_swap_active_sessions(key, avatar_id=aid, apply_all=apply_all)

    logger.info(f"[ModelWeights] Đã kích hoạt model={key} weight={wpath.name} avatar={aid} swapped_sessions={swapped}")
    return {
        "status": "ok",
        "active_model": key,
        "active_weight": wpath.name,
        "swapped_sessions": swapped,
        "models_status": get_models_status(aid),
    }


def rollback_weight_sync(target: str, avatar_id: str | None = None) -> dict[str, Any]:
    """Khôi phục trọng số từ bản .bak (kiểm tra strict=True trước khi đổi, có thể đảo ngược)."""
    t = str(target or "").strip().lower()
    if t == "wav2lip":
        dest_p = resolve_wav2lip_weight_path()
    elif t == "ultralight":
        aid = _safe_avatar_id(avatar_id)
        if aid and (AVATARS_DIR / aid / "ultralight.pth.bak").is_file():
            dest_p = (AVATARS_DIR / aid / "ultralight.pth").resolve()
        else:
            dest_p = (MODELS_DIR / "ultralight.pth").resolve()
    elif t == "musetalk":
        dest_p = (MODELS_DIR / "musetalk" / "musetalkV15" / "unet.pth").resolve()
    elif t in ("onnx", "scrfd_onnx"):
        dest_p = (MODELS_DIR / "scrfd_2.5g_kps.onnx").resolve()
    else:
        raise ValueError(f"Target khôi phục '{target}' không hợp lệ.")

    bak_p = Path(str(dest_p) + ".bak")
    if not bak_p.is_file():
        raise FileNotFoundError(f"Chưa có bản sao lưu {bak_p.name} để khôi phục.")

    if t == "wav2lip":
        val = validate_wav2lip_weight(bak_p, force=True)
    elif t == "ultralight":
        val = validate_ultralight_weight(bak_p, force=True)
    elif t == "musetalk":
        val = validate_musetalk_weight(bak_p)
    else:
        val = validate_onnx_weight(bak_p, force=True)

    if not val.get("ok"):
        raise ValueError(f"Bản sao lưu {bak_p.name} không hợp lệ: {val.get('error')}")

    render_lock = _get_render_lock()
    with _WEIGHT_OP_LOCK, render_lock:
        if dest_p.is_file():
            swap_tmp = Path(str(dest_p) + ".bak.swap")
            shutil.copy2(str(dest_p), str(swap_tmp))
            os.replace(str(bak_p), str(dest_p))
            os.replace(str(swap_tmp), str(bak_p))
        else:
            os.replace(str(bak_p), str(dest_p))
        _clear_all_caches()

    logger.info(f"[ModelWeights] Đã khôi phục {_rel_posix(dest_p)} từ {bak_p.name}")
    return {
        "status": "ok",
        "target": t,
        "file_path": _rel_posix(dest_p),
        "validation": val,
        "models_status": get_models_status(avatar_id),
    }
