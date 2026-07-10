"""归并候选对比图：每个候选 A->B，左 A 末帧，右 B 首帧，画各自 bbox+id。"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from propose_merges import (
    GAP_TOL, DIST_TOL, COLOR_SIM, load, id_spans, center, color_hist, corr,
)

ROOT = Path(__file__).parent
OUT = Path(os.environ.get("DUMP_MERGES_OUT", "/tmp/cba_tracking_cycle/gap_review/merges"))
FONT = ImageFont.load_default()
BIG = ImageFont.load_default()


def extract(mp4: Path, cf: int, dst: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{cf})",
         "-vsync", "vfr", "-frames:v", "1", str(dst)], capture_output=True,
    )
    return dst.exists()


def framed(mp4: Path, cf: int, row: dict, oid: int, label: str, tmp: Path) -> Image.Image | None:
    if not extract(mp4, cf, tmp):
        return None
    img = Image.open(tmp).convert("RGB")
    d = ImageDraw.Draw(img)
    x1, y1 = float(row["x1"]), float(row["y1"])
    x2, y2 = float(row["x2"]), float(row["y2"])
    d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=5)
    d.rectangle([x1, max(0, y1 - 38), x1 + 220, y1], fill=(0, 0, 0))
    d.text((x1 + 8, max(0, y1 - 32)), label, fill=(0, 255, 0), font=FONT)
    return img


def hstack(a: Image.Image, b: Image.Image, title: str, dst: Path) -> None:
    w = a.width + b.width
    h = max(a.height, b.height) + 50
    canvas = Image.new("RGB", (w, h), (17, 24, 39))
    d = ImageDraw.Draw(canvas)
    d.text((10, 8), title, fill=(255, 255, 255), font=BIG)
    canvas.paste(a, (0, 50))
    canvas.paste(b, (a.width, 50))
    canvas.save(dst)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for clip in ["clip1", "clip2", "clip3"]:
        payload = load(clip)
        mp4 = ROOT / f"{clip}_clip_clean.mp4"
        spans = id_spans(payload)
        ids = sorted(spans.keys())
        tmp = Path(f"/tmp/_m_{clip}.png")
        first_hist = {oid: color_hist(mp4, spans[oid]["first_cf"], spans[oid]["first_row"], tmp) for oid in ids}
        last_hist = {oid: color_hist(mp4, spans[oid]["last_cf"], spans[oid]["last_row"], tmp) for oid in ids}
        cands = []
        for a in ids:
            la = spans[a]["last_cf"]; ca = center(spans[a]["last_row"])
            for b in ids:
                if a == b:
                    continue
                fb = spans[b]["first_cf"]; gap = fb - la
                if gap < 1 or gap > GAP_TOL:
                    continue
                cb = center(spans[b]["first_row"])
                dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
                if dist > DIST_TOL:
                    continue
                ha, hb = last_hist.get(a), first_hist.get(b)
                csim = corr(ha, hb) if ha is not None and hb is not None else 0.0
                if csim < COLOR_SIM:
                    continue
                cands.append((a, b, gap, round(dist), round(csim, 2), spans[a]["life"], spans[b]["life"]))
        cands.sort(key=lambda x: -x[4])
        tmp.unlink(missing_ok=True)
        cdir = OUT / clip
        cdir.mkdir(exist_ok=True)
        for a, b, gap, dist, csim, la, lb in cands:
            ia = framed(mp4, spans[a]["last_cf"], spans[a]["last_row"], a,
                        f"A id={a} last cf={spans[a]['last_cf']}", tmp)
            ib = framed(mp4, spans[b]["first_cf"], spans[b]["first_row"], b,
                        f"B id={b} first cf={spans[b]['first_cf']}", tmp)
            if ia is None or ib is None:
                continue
            title = f"{clip} {a}(life{la})->{b}(life{lb}) gap={gap}f dist={dist}px color={csim}"
            dst = cdir / f"{clip}_{a}to{b}_c{csim}.png"
            hstack(ia, ib, title, dst)
            print(f"  {dst.name}")
    print(f"\nmerge pair images -> {OUT}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
