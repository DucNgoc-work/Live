"""
Kiểm định trọng số Ultralight của từng nhân vật và cập nhật data/ultralight_manifest.json.

  python training/ultralight/verify_ultralight_weights.py                     # cả 7 nhân vật
  python training/ultralight/verify_ultralight_weights.py --weights file.pth  # một file bất kỳ

Kiểm: nạp strict=True, chạy thử trên GPU nếu có, ms mỗi khung, NaN/Inf, coords_ultralight.json, mức miệng nghe theo âm thanh.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

from avatars.ultralight import core

ALL_IDS = ("chinh", "mai", "minhthu", "ngoclinh", "phuongloan", "thu")


def verify_weights(path: Path, runs: int = 30) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"strict_load_ok": False, "ms_per_frame": None, "error": "", "device": device}
    try:
        model, meta = core.load_ultralight_checkpoint(path, device=device)
        x, a = torch.rand(1, 6, 160, 160, device=device), torch.randn(1, 16, 32, 32, device=device)
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        with torch.inference_mode():
            for i in range(runs + 5):
                if i == 5:
                    sync()
                    t0 = time.perf_counter()
                out = model(x, a)
            sync()
        if not bool(torch.isfinite(out).all()):
            raise ValueError("Kết quả chứa NaN/Inf.")
        res.update(strict_load_ok=True, ms_per_frame=round((time.perf_counter() - t0) * 1000 / runs, 2), meta=meta)
    except Exception as exc:
        res["error"] = str(exc)
    return res


def check_avatar(aid: str) -> dict:
    d = core.AVATARS_DIR / aid
    n = next((c for s in ("frames", "full_imgs") if (c := sum(1 for _ in (d / s).glob("*.*g")))), 0)
    boxes = core.read_json(d / "coords_ultralight.json")
    coords_ok = bool(n) and len(boxes) == n and all(len(b) == 4 and min(b[2:]) > 24 for b in boxes)
    weight = core.find_weight(aid)
    row = {"coords_ultralight": f"{len(boxes)}/{n} khung", "coords_ok": coords_ok, "weight_path": "", "source_type": "", "strict_load_ok": False,
           "val_loss": None, "ms_per_frame": None, "audio_response": None, "sha256": "", "status": "missing_weights", "error": ""}
    if weight:
        res = verify_weights(weight)
        meta = res.get("meta") or {}
        response = meta.get("audio_response")
        if response is None:
            response = core.read_json(Path(f"{weight}.audio.json")).get("audio_response")
        row.update(weight_path=weight.relative_to(ROOT).as_posix(), strict_load_ok=res["strict_load_ok"], ms_per_frame=res["ms_per_frame"],
                   error=res["error"], source_type=meta.get("source_type", ""), val_loss=meta.get("final_loss"), audio_response=response,
                   sha256=core.file_sha256(weight))
        row["status"] = ("invalid_weights" if not res["strict_load_ok"] else "no_lip_sync" if response is not None and response < core.MIN_AUDIO_RESPONSE
                         else "ready")
    if not n:
        row["status"] = "missing_avatar_data"
        row["error"] = f"thiếu data/avatars/{aid}/source.mp4"
    elif weight and row["status"] == "ready" and not coords_ok:
        row["status"] = "missing_avatar_data"
        row["error"] = "coords_ultralight.json không khớp số khung hình"
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm định trọng số Ultralight")
    ap.add_argument("--avatar_id", nargs="+", default=["all"])
    ap.add_argument("--weights", default="", help="Chỉ kiểm một file, không ghi manifest")
    args = ap.parse_args()
    if args.weights:
        res = verify_weights(Path(args.weights).resolve())
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["strict_load_ok"] else 1
    ids = list(ALL_IDS) if "all" in args.avatar_id else args.avatar_id
    manifest = core.read_json(core.MANIFEST)
    rows = manifest.setdefault("avatars", {})
    print(f"{'nhân vật':11s} {'coords':13s} {'strict':6s} {'ms':>6s} {'val_loss':>9s} {'nghe tiếng':>10s}  trạng thái / trọng số")
    for aid in ids:
        r = rows[aid] = check_avatar(aid)
        show = lambda v, f: "-" if v is None else format(v, f)
        print(f"{aid:11s} {r['coords_ultralight']:13s} {'có' if r['strict_load_ok'] else '-':6s} {show(r['ms_per_frame'], '.1f'):>6s} "
              f"{show(r['val_loss'], '.4f'):>9s} {show(r['audio_response'], '.3f'):>10s}  {r['status']} {r['weight_path']} {r['error']}")
    manifest["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    core.MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(rows[a]["status"] == "ready" for a in ids) else 1


if __name__ == "__main__":
    sys.exit(main())
