"""抽可疑 gap 的「断前帧 + 重现帧」对比图。

对每个可疑 id 的每个 gap，抽 gap 前该 id 出现的最后一帧、gap 后重现的第一帧，
PIL 画 bbox + id，左右拼一张，让人类判断是否同一人。

Env:
  DUMP_CLIPS  逗号分隔，默认 clip1,clip2,clip3
  DUMP_OUT    输出根，默认 /tmp/cba_tracking_cycle/gap_review
  DUMP_GAP_MIN gap 帧数下限，默认 6
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("DUMP_OUT", "/tmp/cba_tracking_cycle/gap_review"))
CLIPS = os.environ.get("DUMP_CLIPS", "clip1,clip2,clip3").split(",")
GAP_MIN = int(os.environ.get("DUMP_GAP_MIN", "6"))

SUS = {
    "clip1": {66, 68, 82, 98, 284, 313, 314},
    "clip2": {5, 55, 241, 244, 248, 274},
    "clip3": {191, 219, 220, 227, 305, 333},
}

FONT = ImageFont.load_default()


def load_clip(clip: str) -> dict:
    return json.loads((ROOT / f"{clip}_tracks_window.json").read_text())


def id_frames(payload: dict) -> dict[int, list[int]]:
    """obj_id -> 排序去重的 clip_frame 列表。"""
    idf: dict[int, list[int]] = {}
    for fr in payload["frames"]:
        cf = int(fr["clip_frame"])
        for r in fr["rows"]:
            idf.setdefault(int(r["obj_id"]), []).append(cf)
    return {k: sorted(set(v)) for k, v in idf.items()}


def rows_at(payload: dict, cf: int, oid: int) -> list[dict]:
    for fr in payload["frames"]:
        if int(fr["clip_frame"]) == cf:
            return [r for r in fr["rows"] if int(r["obj_id"]) == oid]
    return []


def extract_frame(mp4: Path, clip_frame: int, dst: Path) -> Path:
    """ffmpeg 抽 clip_frame 对应的 PNG（start_time=0，cf/fps 秒）。"""
    t = clip_frame / 25.0
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(t), "-i", str(mp4),
         "-frames:v", "1", str(dst)],
        check=True, capture_output=True,
    )
    return dst


def draw_box(img_path: Path, row: dict, oid: int) -> Image.Image:
    img = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(img)
    x1, y1 = float(row["x1"]), float(row["y1"])
    x2, y2 = float(row["x2"]), float(row["y2"])
    d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
    label = f"id={oid}"
    d.rectangle([x1, max(0, y1 - 34), x1 + 110, y1], fill=(0, 0, 0))
    d.text((x1 + 6, max(0, y1 - 30)), label, fill=(0, 255, 0), font=FONT)
    return img


def stack(left: Image.Image, right: Image.Image, title: str, dst: Path) -> None:
    w = max(left.width, right.width)
    h = left.height + right.height + 60
    canvas = Image.new("RGB", (w, h), (17, 24, 39))
    d = ImageDraw.Draw(canvas)
    d.text((10, 12), title, fill=(255, 255, 255), font=FONT)
    canvas.paste(left, (0, 60))
    canvas.paste(right, (0, 60 + left.height))
    canvas.save(dst)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n_made = 0
    for clip in CLIPS:
        if clip not in SUS:
            continue
        payload = load_clip(clip)
        mp4 = ROOT / f"{clip}_clip_clean.mp4"
        idf = id_frames(payload)
        cdir = OUT / clip
        cdir.mkdir(parents=True, exist_ok=True)
        for oid in sorted(SUS[clip]):
            fs = idf.get(oid, [])
            if len(fs) < 2:
                continue
            for i in range(1, len(fs)):
                gap = fs[i] - fs[i - 1]
                if gap < GAP_MIN:
                    continue
                before_cf, after_cf = fs[i - 1], fs[i]
                rb = rows_at(payload, before_cf, oid)
                ra = rows_at(payload, after_cf, oid)
                if not rb or not ra:
                    continue
                p1 = extract_frame(mp4, before_cf, cdir / f"tmp_{oid}_before.png")
                p2 = extract_frame(mp4, after_cf, cdir / f"tmp_{oid}_after.png")
                left = draw_box(p1, rb[0], oid)
                right = draw_box(p2, ra[0], oid)
                title = f"{clip} id={oid} gap={gap}f  before cf={before_cf} -> after cf={after_cf}"
                dst = cdir / f"{clip}_id{oid}_gap{gap}_cf{before_cf}-{after_cf}.png"
                stack(left, right, title, dst)
                p1.unlink()
                p2.unlink()
                print(f"  {dst.name}")
                n_made += 1
    print(f"\nDONE {n_made} pair images under {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
