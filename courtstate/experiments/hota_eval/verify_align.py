"""验证帧↔bbox 全局对齐：抽 stable id 的多个帧，画框，看是否全程落在人上。

clip1 id=314 life=97（几乎全程）、clip3 id=333 life=92。
若这些稳定轨迹的框也落空 = 重编 mp4 造成帧错位，所有判定作废。
若稳定轨迹框准 = 对齐没问题，空框是 tracker 本身问题。
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("VERIFY_ALIGN_OUT", "/tmp/cba_tracking_cycle/gap_review/align"))
FONT = ImageFont.load_default()

CHECKS = [
    ("clip1", 314, [0, 25, 50, 75, 99]),
    ("clip3", 333, [0, 25, 50, 75, 99]),
]


def load(c: str) -> dict:
    return json.loads((ROOT / f"{c}_tracks_window.json").read_text())


def row_at(payload: dict, cf: int, oid: int) -> dict | None:
    for fr in payload["frames"]:
        if int(fr["clip_frame"]) == cf:
            for r in fr["rows"]:
                if int(r["obj_id"]) == oid:
                    return r
    return None


def extract(mp4: Path, cf: int, dst: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{cf})",
         "-vsync", "vfr", "-frames:v", "1", str(dst)],
        check=True, capture_output=True,
    )
    return dst


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for clip, oid, frames in CHECKS:
        payload = load(clip)
        mp4 = ROOT / f"{clip}_clip_clean.mp4"
        for cf in frames:
            row = row_at(payload, cf, oid)
            if row is None:
                print(f"  {clip} id={oid} cf={cf}: no row")
                continue
            raw = OUT / f"{clip}_id{oid}_cf{cf}.png"
            extract(mp4, cf, raw)
            img = Image.open(raw).convert("RGB")
            d = ImageDraw.Draw(img)
            x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
            d.rectangle([x1, y1, x2, y2], outline=(255, 215, 0), width=4)
            d.rectangle([x1, max(0, y1 - 30), x1 + 130, y1], fill=(0, 0, 0))
            d.text((x1 + 6, max(0, y1 - 26)), f"{clip} id={oid} cf={cf}", fill=(255, 215, 0), font=FONT)
            img.save(raw)
            print(f"  {raw.name}")
    print(f"\nalign check -> {OUT}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
