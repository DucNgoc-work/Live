import argparse
import json
import os
import shutil
import uuid
from typing import Callable

from avatars.wav2lip.genavatar import compute_smooth_coords_for_frames
from utils.audio import extract_ref_wav_from_video
from utils.avatar_prep import (
    extract_video_frames_25fps,
    generate_blend_masks,
    precompute_musetalk_latents,
    update_preview_jpg,
)
from utils.logger import get_logger

logger = get_logger("MuseTalkGenAvatar")


def _valid_avatar_id(avatar_id: str) -> bool:
    return bool(
        avatar_id
        and avatar_id not in (".", "..")
        and all(ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in avatar_id)
    )


def generate_avatar(
    video_path: str,
    avatar_id: str,
    save_path: str = "data/avatars",
    fps: int = 25,
    use_face_parsing: bool = True,
    progress_callback: Callable[[int], None] | None = None,
) -> dict:
    """Chuẩn hóa bóc tách nhân vật cho MuseTalk (và tương thích Wav2Lip/Ultralight):
    1. Tách khung hình sạch chuẩn 25 FPS (không watermark LiveTalking) -> frames/*.jpg
    2. Tọa độ khuôn mặt mượt S3FD + Gaussian 9 khung -> coords.json
    3. Mặt nạ hòa trộn mượt vùng miệng/cằm -> blend_masks.npz
    4. Tiền tính toán VAE latents FP16 của MuseTalk -> latents.pt
    5. Tách giọng gốc sạch mono 24kHz (6-12s, afftdn + silenceremove) -> ref.wav
    """
    if not _valid_avatar_id(avatar_id):
        raise ValueError(f"Avatar ID không hợp lệ: {avatar_id}")

    video_path = os.path.abspath(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    avatar_dir = os.path.join(save_path, avatar_id)
    os.makedirs(avatar_dir, exist_ok=True)

    token = uuid.uuid4().hex
    temp_frames = os.path.join(avatar_dir, f".frames_build_{token}")
    temp_coords = os.path.join(avatar_dir, f".coords_build_{token}.json")
    temp_masks = os.path.join(avatar_dir, f".masks_build_{token}.npz")
    temp_latents = os.path.join(avatar_dir, f".latents_build_{token}.pt")

    frames_dir = os.path.join(avatar_dir, "frames")
    coords_path = os.path.join(avatar_dir, "coords.json")
    masks_path = os.path.join(avatar_dir, "blend_masks.npz")
    latents_path = os.path.join(avatar_dir, "latents.pt")
    preview_path = os.path.join(avatar_dir, "preview.jpg")
    info_path = os.path.join(avatar_dir, "avator_info.json")
    ref_wav_path = os.path.join(avatar_dir, "ref.wav")

    old_frames = os.path.join(avatar_dir, f".frames_prev_{token}")
    old_coords = os.path.join(avatar_dir, f".coords_prev_{token}.json")
    old_masks = os.path.join(avatar_dir, f".masks_prev_{token}.npz")
    old_latents = os.path.join(avatar_dir, f".latents_prev_{token}.pt")

    backups: list[tuple[str, str, bool]] = []
    installed: list[tuple[str, bool]] = []

    try:
        if progress_callback:
            progress_callback(5)

        # 1. Tách frame sạch chuẩn 25 FPS
        frame_paths = extract_video_frames_25fps(video_path, temp_frames, fps=fps)
        n_frames = len(frame_paths)
        if n_frames == 0:
            raise ValueError("Video không có khung hình hợp lệ.")
        if progress_callback:
            progress_callback(25)

        # 2. Phát hiện & làm mượt coords.json
        coords = compute_smooth_coords_for_frames(frame_paths, stride=5)
        with open(temp_coords, "w", encoding="utf-8") as f:
            json.dump(coords, f)
        if progress_callback:
            progress_callback(45)

        # 3. Tạo mask hòa trộn mượt vùng miệng/cằm
        masks_ok = generate_blend_masks(
            frame_paths,
            coords,
            temp_masks,
            use_face_parsing=use_face_parsing,
            progress_callback=(lambda p: progress_callback(45 + int(p * 0.2))) if progress_callback else None,
        )

        # 4. Tiền xử lý VAE latents FP16 của MuseTalk
        latents_ok = precompute_musetalk_latents(
            frame_paths,
            coords,
            temp_latents,
            fps=fps,
            progress_callback=(lambda p: progress_callback(65 + int(p * 0.25))) if progress_callback else None,
        )

        # 5. Atomic swap vào thư mục chính
        swap_items = [
            (temp_frames, frames_dir, old_frames, True),
            (temp_coords, coords_path, old_coords, False),
        ]
        if masks_ok and os.path.isfile(temp_masks):
            swap_items.append((temp_masks, masks_path, old_masks, False))
        if latents_ok and os.path.isfile(temp_latents):
            swap_items.append((temp_latents, latents_path, old_latents, False))

        for _, target_p, backup_p, is_dir in swap_items:
            exists = os.path.isdir(target_p) if is_dir else os.path.isfile(target_p)
            if exists:
                os.replace(target_p, backup_p)
                backups.append((target_p, backup_p, is_dir))

        try:
            for temp_p, target_p, _, is_dir in swap_items:
                os.replace(temp_p, target_p)
                installed.append((target_p, is_dir))
        except Exception:
            for target_p, is_dir in reversed(installed):
                if is_dir and os.path.isdir(target_p):
                    shutil.rmtree(target_p, ignore_errors=True)
                elif not is_dir and os.path.isfile(target_p):
                    os.remove(target_p)
            for target_p, backup_p, is_dir in backups:
                exists = os.path.isdir(backup_p) if is_dir else os.path.isfile(backup_p)
                if exists and not os.path.exists(target_p):
                    os.replace(backup_p, target_p)
            raise

        for _, backup_p, is_dir in backups:
            if is_dir and os.path.isdir(backup_p):
                shutil.rmtree(backup_p, ignore_errors=True)
            elif not is_dir and os.path.isfile(backup_p):
                os.remove(backup_p)

        final_frames = [
            os.path.join(frames_dir, os.path.basename(p)) for p in frame_paths
        ]
        update_preview_jpg(final_frames, preview_path)

        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "avatar_id": avatar_id,
                    "video_path": video_path,
                    "fps": int(fps),
                    "num_frames": n_frames,
                    "has_blend_masks": masks_ok,
                    "has_musetalk_latents": latents_ok,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        if progress_callback:
            progress_callback(92)

        # 6. Tạo thêm bộ căn chỉnh GỐC cho MuseTalk (coords_mt.pkl, mask/, mask_coords.pkl, latents_mt.pt)
        native_info = {}
        try:
            from utils.musetalk_native_prep import prepare_native_musetalk
            native_info = prepare_native_musetalk(avatar_id, extra_margin=10, parsing_mode="mouth_chin")
        except Exception as exc:
            logger.warning(f"Bỏ qua bước native MuseTalk prep cho '{avatar_id}': {exc}")

        # 7. Tách giọng gốc sạch ref.wav (mono 24kHz, 6-12s) + cập nhật avatar_voices.json
        ref_ok = False
        try:
            ref_ok = extract_ref_wav_from_video(
                video_path,
                ref_wav_path,
                sample_rate=24000,
                min_sec=6.0,
                max_sec=12.0,
            )
            if ref_ok and os.path.isfile(ref_wav_path):
                from extract_ref_voices import update_voice_entry

                rel_ref = os.path.relpath(ref_wav_path).replace("\\", "/")
                update_voice_entry(avatar_id, rel_ref)
        except Exception as exc:
            logger.warning(f"Cảnh báo tách ref.wav cho '{avatar_id}': {exc}")

        if progress_callback:
            progress_callback(100)

        msg = (
            f"Hoàn tất bóc tách '{avatar_id}': {n_frames} frames @ {fps} FPS | "
            f"blend_masks={masks_ok} | latents_fp16={latents_ok} | native_mt={bool(native_info)} | ref.wav={ref_ok}"
        )
        print(msg)
        logger.info(msg)
        return {
            "avatar_id": avatar_id,
            "model": "musetalk",
            "fps": int(fps),
            "frames": n_frames,
            "frames_dir": frames_dir,
            "coords_path": coords_path,
            "coords_mt_path": native_info.get("coords_mt_path", ""),
            "blend_masks_path": masks_path if masks_ok else "",
            "latents_path": latents_path if latents_ok else "",
            "latents_mt_path": native_info.get("latents_mt_path", ""),
            "ref_wav": ref_wav_path if (ref_ok or os.path.isfile(ref_wav_path)) else "",
        }
    finally:
        if os.path.isdir(temp_frames):
            shutil.rmtree(temp_frames, ignore_errors=True)
        for tf in (temp_coords, temp_masks, temp_latents):
            if os.path.isfile(tf):
                try:
                    os.remove(tf)
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(
        description="Bóc tách nhân vật chuẩn 25 FPS (frames, coords.json, blend_masks.npz, FP16 latents.pt, ref.wav)"
    )
    parser.add_argument("--video_path", "--file", dest="video_path", type=str, default="")
    parser.add_argument("--avatar_id", type=str, default="chinh")
    parser.add_argument("--save_path", type=str, default="data/avatars")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--no-face-parsing", action="store_true")
    parser.add_argument("--all", action="store_true", help="Bóc tách tất cả nhân vật có source.mp4")
    args = parser.parse_args()

    if args.all:
        if not os.path.isdir(args.save_path):
            raise FileNotFoundError(f"Không tìm thấy thư mục {args.save_path}")
        for aid in sorted(os.listdir(args.save_path)):
            vid = os.path.join(args.save_path, aid, "source.mp4")
            if os.path.isfile(vid):
                print(f"\n=== Đang xử lý nhân vật: {aid} ===")
                generate_avatar(
                    video_path=vid,
                    avatar_id=aid,
                    save_path=args.save_path,
                    fps=args.fps,
                    use_face_parsing=not args.no_face_parsing,
                )
        return

    vid = args.video_path or os.path.join(args.save_path, args.avatar_id, "source.mp4")
    generate_avatar(
        video_path=vid,
        avatar_id=args.avatar_id,
        save_path=args.save_path,
        fps=args.fps,
        use_face_parsing=not args.no_face_parsing,
    )


if __name__ == "__main__":
    main()
