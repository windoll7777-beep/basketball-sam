"""精确帧号抽帧复核「空框」case。

用 -vf select=eq(n,cf) 精确抽第 cf 帧（避免 fast-seek 误差），重画 bbox+id。
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("DUMP_RECHECK_OUT", "/tmp/cba_tracking_cycle/gap_review/recheck"))
FONT = ImageFont.load_default()

# (clip, clip_frame, obj_id, tag)
RECHECK = [
    ("clip2", 41, 244, "244_before"),
    ("clip2", 87, 244, "244_after"),
    ("clip2", 42, 274, "274_before"),
    ("clip2", 48, 274, "274_after"),
    ("clip3", 46, 191, "191_before"),
    ("clip3", 55, 191, "191_after"),
    ("clip3", 64, 220, "220_before"),
    ("clip3", 72, 220, "220_after"),
    ("clip3", 87, 227, "227_before"),
    ("clip3", 98, 227, "227_after"),
    ("clip3", 6, 305, "305_before"),
    ("clip3", 42, 305, "305_after"),
]


def load(clip: str) -> dict:
    return json.loads((ROOT / f"{clip}_tracks_window.json").read_text())


def row_at(payload: dict, cf: int, oid: int) -> dict | None:
    for fr in payload["frames"]:
        if int(fr["clip_frame"]) == cf:
            for r in fr["rows"]:
                if int(r["obj_id"]) == oid:
                    return r
    return None


def extract_exact(mp4: Path, cf: int, dst: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{cf})",
         "-vsync", "vfr", "-frames:v", "1", str(dst)],
        check=True, capture_output=True,
    )
    return dst


def draw(img_path: Path, row: dict, oid: int, tag: str) -> Path:
    img = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(img)
    x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
    d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
    d.rectangle([x1, max(0, y1 - 34), x1 + 130, y1], fill=(0, 0, 0))
    d.text((x1 + 6, max(0, y1 - 30)), tag, fill=(0, 255, 0), font=FONT)
    out = img_path.parent / (img_path.stem + "_boxed.png")
    img.save(out)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for clip, cf, oid, tag in RECHECK:
        payload = load(clip)
        mp4 = ROOT / f"{clip}_clip_clean.mp4"
        row = row_at(payload, cf, oid)
        if row is None:
            print(f"  {tag}: no row for id={oid} cf={cf} (空框=该帧此id无检测, 正常gap)")
            continue
        raw = OUT / f"{tag}_cf{cf}.png"
        extract_exact(mp4, cf, raw)
        boxed = draw(raw, row, oid, f"{tag} id={oid}")
        raw.unlink()
        print(f"  {boxed.name}")
    print(f"\nrecheck images -> {OUT}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
