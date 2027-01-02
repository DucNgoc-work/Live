"""
Một lệnh làm trọn Ultralight cho từng nhân vật: chuẩn bị dữ liệu, huấn luyện trên GPU, kiểm định.

  python scripts/train_ultralight.py --avatar_id all --bootstrap-from-musetalk   # cả 7 nhân vật, ai đã có bản tốt thì bỏ qua
  python scripts/train_ultralight.py --avatar_id minhthu --force                 # làm lại một người (vd. vừa thêm data/raw_videos/minhthu.mp4)
  python scripts/train_ultralight.py --avatar_id all --verify-only

Phần việc nằm ở training/ultralight/. Mỗi bước là một tiến trình riêng nên VRAM được trả hết trước bước sau.
Card 8GB: hãy tắt server trước khi chạy.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
STEPS = ROOT / "training" / "ultralight"
ALL_IDS = ("chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "thu")


def step(name: str, *args: str) -> int:
    print(f"\n##### {name} {' '.join(args)}", flush=True)
    return subprocess.run([sys.executable, "-u", str(STEPS / name), *args], cwd=ROOT).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Chuẩn bị dữ liệu + huấn luyện + kiểm định Ultralight")
    ap.add_argument("--avatar_id", nargs="+", default=["all"])
    ap.add_argument("--all", action="store_true", help="Như --avatar_id all")
    ap.add_argument("--bootstrap-from-musetalk", action="store_true")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", "--batch_size", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true", help="Làm lại cả dữ liệu lẫn trọng số đã có")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    ids = list(ALL_IDS) if args.all or "all" in args.avatar_id else args.avatar_id
    if args.verify_only:
        return step("verify_ultralight_weights.py", "--avatar_id", *ids)

    from avatars.ultralight import core

    todo = [a for a in ids if args.force or args.resume or core.read_meta(core.avatar_weight_path(a)).get("audio_response", 0) < core.MIN_AUDIO_RESPONSE]
    for a in set(ids) - set(todo):
        print(f"[ĐÃ CÓ] {a}: {core.avatar_weight_path(a)}")
    if not todo:
        return step("verify_ultralight_weights.py", "--avatar_id", *ids)
    step("prepare_dataset.py", "--avatar_id", *todo, *(["--bootstrap-from-musetalk"] if args.bootstrap_from_musetalk else []), *(["--force"] if args.force else []))
    ready = [a for a in todo if (ROOT / "data" / "ultralight_train" / a / "dataset.npz").is_file()]
    if not ready:
        return 1
    rc = step("train_ultralight.py", "--avatar_id", *ready, "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), *(["--resume"] if args.resume else []))
    return 1 if rc or len(ready) < len(todo) else 0


if __name__ == "__main__":
    sys.exit(main())
