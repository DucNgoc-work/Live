import glob
import hashlib
import json
import os
import shutil
import subprocess
from typing import Callable

import cv2
import numpy as np

from utils.audio import _resolve_ffmpeg_exe
from utils.logger import get_logger

logger = get_logger("AvatarPrep")


def coords_sha1(coords: list[list[int]] | None) -> str:
    """Tính hash ngắn đại diện cho coords.json để kiểm tra khớp với latents.pt / blend_masks.npz."""
    if not coords:
        return ""
    payload = json.dumps(coords, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def compute_face_yxyx(
    coord: list[int] | tuple[int, int, int, int] | None,
    frame_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Chuyển tọa độ [x, y, w, h] (hoặc [y1, y2, x1, x2]) sang hộp cắt (y1, y2, x1, x2)
    khớp chính xác 100% giữa lúc bóc tách (latents.pt / blend_masks.npz) và lúc Live."""
    H, W = frame_shape
    if coord and len(coord) == 4:
        a, b, c, d = [int(v) for v in coord]
        x1, y1, x2, y2 = a, b, a + c, b + d
        if x2 > W + 4 or y2 > H + 4 or c <= 20 or d <= 20:
            y1, y2, x1, x2 = a, b, c, d
        pad_b = int((y2 - y1) * 0.08)
        y1 = max(0, y1)
        y2 = min(H, y2 + pad_b)
        x1 = max(0, x1)
        x2 = min(W, x2)
        if y2 - y1 > 24 and x2 - x1 > 24:
            return y1, y2, x1, x2
    return int(H * 0.15), int(H * 0.78), int(W * 0.25), int(W * 0.75)


def extract_video_frames_25fps(
    video_path: str,
    out_dir: str,
    fps: int = 25,
) -> list[str]:
    """Tách khung hình sạch chuẩn FPS (mặc định 25 FPS, không vẽ watermark).
    Ưu tiên FFmpeg (-vf fps=25), fallback OpenCV resampling theo trục thời gian."""
    os.makedirs(out_dir, exist_ok=True)
    target_fps = max(1, int(fps))

    ffmpeg_exe = _resolve_ffmpeg_exe()
    if ffmpeg_exe:
        pattern = os.path.join(out_dir, "%05d.jpg")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-i",
            video_path,
            "-vf",
            f"fps={target_fps}",
            "-q:v",
            "2",
            "-start_number",
            "0",
            pattern,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                paths = sorted(glob.glob(os.path.join(out_dir, "*.jpg")))
                if paths:
                    logger.info(
                        f"Đã tách {len(paths)} khung hình chuẩn {target_fps} FPS bằng FFmpeg -> {out_dir}"
                    )
                    return paths
            else:
                logger.warning(f"FFmpeg tách khung lỗi ({proc.stderr.strip()}) -> fallback OpenCV.")
        except Exception as exc:
            logger.warning(f"Không chạy được FFmpeg tách khung ({exc}) -> fallback OpenCV.")

    # Fallback OpenCV: lấy mẫu lại đúng theo trục thời gian target_fps
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0.0 or src_fps > 240.0:
            src_fps = float(target_fps)

        frames_raw = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames_raw.append(frame)
        if not frames_raw:
            raise ValueError("Video không có khung hình hợp lệ.")

        duration = len(frames_raw) / src_fps
        n_out = max(1, int(round(duration * target_fps)))
        out_paths: list[str] = []
        for k in range(n_out):
            src_idx = min(len(frames_raw) - 1, int(round(k * src_fps / float(target_fps))))
            p = os.path.join(out_dir, f"{k:05d}.jpg")
            if not cv2.imwrite(p, frames_raw[src_idx], [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise IOError(f"Không ghi được khung hình: {p}")
            out_paths.append(p)
        logger.info(
            f"Đã tách {len(out_paths)} khung hình chuẩn {target_fps} FPS (OpenCV từ {src_fps:.2f} FPS) -> {out_dir}"
        )
        return out_paths
    finally:
        cap.release()


def build_default_lower_face_mask(size: int = 256) -> np.ndarray:
    """Tạo mask elip mượt vùng miệng + cằm (uint8 0..255), bảo vệ sống mũi và hai bên má."""
    s = int(size)
    mask = np.zeros((s, s), dtype=np.float32)
    cx, cy = int(s * 0.50), int(s * 0.76)
    ax, ay = max(4, int(s * 0.30)), max(4, int(s * 0.185))
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)

    # Chuyển tiếp mềm ở ranh giới trên (y từ 0.50 -> 0.58) để không cắt cứng quanh mũi
    ramp = np.ones((s, 1), dtype=np.float32)
    y_lo = int(s * 0.50)
    y_hi = int(s * 0.58)
    ramp[:y_lo, 0] = 0.0
    if y_hi > y_lo:
        ramp[y_lo:y_hi, 0] = np.linspace(0.0, 1.0, y_hi - y_lo, dtype=np.float32)
    mask *= ramp

    k = max(13, (s // 10) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.clip(mask * 255.0, 0.0, 255.0).astype(np.uint8)


def generate_blend_masks(
    frame_paths: list[str],
    coords: list[list[int]],
    out_npz_path: str,
    use_face_parsing: bool = True,
    progress_callback: Callable[[int], None] | None = None,
) -> bool:
    """Sinh mảng mặt nạ hòa trộn mượt (N, 256, 256) uint8 lưu tại blend_masks.npz.
    Ưu tiên BiSeNet FaceParsing (mode='jaw') trên CUDA, kết hợp elip miệng dưới và làm mượt Gaussian."""
    if not frame_paths:
        return False

    n = len(frame_paths)
    default_mask = build_default_lower_face_mask(256)
    default_f = default_mask.astype(np.float32) / 255.0

    # Elip an toàn vùng môi dưới đảm bảo khẩu hình không bao giờ bị khuyết
    mouth_core = np.zeros((256, 256), dtype=np.float32)
    cv2.ellipse(mouth_core, (128, 190), (62, 34), 0, 0, 360, 1.0, -1)
    mouth_core = cv2.GaussianBlur(mouth_core, (17, 17), 0)

    # Mặt nạ chuyển tiếp dọc bảo vệ mắt & sống mũi
    upper_ramp = np.ones((256, 1), dtype=np.float32)
    upper_ramp[:128, 0] = 0.0  # y < 0.50 -> 0
    upper_ramp[128:148, 0] = np.linspace(0.0, 1.0, 20, dtype=np.float32)

    fp = None
    resnet_p = os.path.join("models", "face-parse-bisent", "resnet18-5c106cde.pth")
    model_p = os.path.join("models", "face-parse-bisent", "79999_iter.pth")
    if use_face_parsing and os.path.isfile(resnet_p) and os.path.isfile(model_p):
        try:
            from avatars.musetalk.utils.face_parsing import FaceParsing

            fp = FaceParsing(left_cheek_width=85, right_cheek_width=85)
            logger.info("Đã nạp FaceParsing (BiSeNet) để tạo blend_masks.npz mượt.")
        except Exception as exc:
            logger.warning(f"Không nạp được FaceParsing ({exc}) -> dùng mask elip mượt mặc định.")
            fp = None

    masks = np.empty((n, 256, 256), dtype=np.uint8)
    fp_ok_count = 0

    try:
        from PIL import Image

        for i, p in enumerate(frame_paths):
            if fp is None:
                masks[i] = default_mask
            else:
                try:
                    frame = cv2.imread(p)
                    if frame is None:
                        masks[i] = default_mask
                    else:
                        c = coords[i] if i < len(coords) else None
                        y1, y2, x1, x2 = compute_face_yxyx(c, frame.shape[:2])
                        roi = frame[y1:y2, x1:x2]
                        if roi.size == 0:
                            masks[i] = default_mask
                        else:
                            roi_256 = cv2.resize(roi, (256, 256), interpolation=cv2.INTER_AREA)
                            pil_img = Image.fromarray(cv2.cvtColor(roi_256, cv2.COLOR_BGR2RGB))
                            seg_img = fp(pil_img, size=(512, 512), mode="jaw")
                            seg_arr = np.asarray(seg_img, dtype=np.float32) / 255.0
                            if seg_arr.shape != (256, 256):
                                seg_arr = cv2.resize(seg_arr, (256, 256), interpolation=cv2.INTER_LINEAR)
                            # Giao với ramp trên + vùng elip bao phủ hợp lý để không lộ viền cằm/má
                            combined = np.maximum(seg_arr * default_f, mouth_core * 0.98)
                            combined = np.maximum(combined, seg_arr * upper_ramp * 0.90)
                            # Thu gọn nhẹ hai biên tránh tràn sang tóc/tai
                            combined[:, :14] = 0.0
                            combined[:, -14:] = 0.0
                            combined *= upper_ramp
                            # Feather mượt (21x21)
                            combined = cv2.GaussianBlur(combined, (21, 21), 0)
                            # Ép nhẹ lõi miệng gần 1.0 để MuseTalk mở miệng rõ nét
                            final_m = np.clip(np.maximum(combined, mouth_core * 0.95) * upper_ramp, 0.0, 1.0)
                            final_m = cv2.GaussianBlur(final_m, (15, 15), 0)
                            masks[i] = np.clip(final_m * 255.0, 0.0, 255.0).astype(np.uint8)
                            fp_ok_count += 1
                except Exception:
                    masks[i] = default_mask

            if progress_callback and (i == n - 1 or (i + 1) % 20 == 0):
                progress_callback(int((i + 1) * 100 / n))
    finally:
        if fp is not None:
            del fp
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    os.makedirs(os.path.dirname(out_npz_path) or ".", exist_ok=True)
    tmp_path = out_npz_path + ".tmp.npz"
    sha = coords_sha1(coords)
    np.savez_compressed(tmp_path, masks=masks, coords_sha1=np.asarray(sha))
    os.replace(tmp_path, out_npz_path)
    logger.info(
        f"Đã lưu blend_masks.npz ({n} masks, face_parsing={fp_ok_count}/{n}) -> {out_npz_path}"
    )
    return True


def precompute_musetalk_latents(
    frame_paths: list[str],
    coords: list[list[int]],
    out_pt_path: str,
    fps: int = 25,
    progress_callback: Callable[[int], None] | None = None,
) -> bool:
    """Tiền tính toán toàn bộ MuseTalk VAE latents (FP16, [N, 8, 32, 32]) và lưu ra đĩa latents.pt."""
    vae_dir = os.path.join("models", "sd-vae-ft-mse")
    if not os.path.isdir(vae_dir):
        logger.warning(f"Thiếu thư mục {vae_dir} -> bỏ qua precompute latents.pt.")
        return False
    if not frame_paths:
        return False

    import torch
    from avatars.musetalk.models.vae import VAE

    use_fp16 = torch.cuda.is_available()
    vae = None
    try:
        vae = VAE(model_path=vae_dir, resized_img=256, use_float16=use_fp16)
        vae.vae.eval()
        latent_list: list[torch.Tensor] = []
        n = len(frame_paths)

        with torch.inference_mode():
            for i, p in enumerate(frame_paths):
                frame = cv2.imread(p)
                if frame is None:
                    raise IOError(f"Không đọc được khung hình: {p}")
                c = coords[i] if i < len(coords) else None
                y1, y2, x1, x2 = compute_face_yxyx(c, frame.shape[:2])
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    crop = frame
                face_256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
                lat = vae.get_latents_for_unet(face_256)
                latent_list.append(lat.detach().to(device="cpu", dtype=torch.float16))
                if progress_callback and (i == n - 1 or (i + 1) % 20 == 0):
                    progress_callback(int((i + 1) * 100 / n))

        latents_tensor = torch.cat(latent_list, dim=0)  # [N, 8, 32, 32] FP16
        os.makedirs(os.path.dirname(out_pt_path) or ".", exist_ok=True)
        tmp_path = out_pt_path + ".tmp"
        torch.save(
            {
                "latents": latents_tensor,
                "num_frames": int(n),
                "fps": int(fps),
                "img_size": 256,
                "dtype": "float16",
                "coords_sha1": coords_sha1(coords),
            },
            tmp_path,
        )
        os.replace(tmp_path, out_pt_path)
        size_mb = os.path.getsize(out_pt_path) / (1024.0 * 1024.0)
        logger.info(
            f"Đã lưu MuseTalk FP16 latents.pt {tuple(latents_tensor.shape)} ({size_mb:.2f} MB) -> {out_pt_path}"
        )
        return True
    except Exception as exc:
        logger.error(f"Lỗi precompute MuseTalk latents: {exc}")
        return False
    finally:
        if vae is not None:
            del vae
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def update_preview_jpg(frame_paths: list[str], out_preview_path: str):
    """Lưu khung hình đầu tiên làm preview.jpg sạch."""
    if not frame_paths:
        return
    try:
        shutil.copy2(frame_paths[0], out_preview_path)
    except Exception:
        pass
