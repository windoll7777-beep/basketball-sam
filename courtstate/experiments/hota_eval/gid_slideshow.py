"""把某 global_id 的所有 tracklet 中段帧拼成 1秒/帧 的视频/gif（带 bbox 框）。"""
from __future__ import annotations
import json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

VIDEO = "cba_test3.mp4"
TRACKS = "/tmp/cba_c/assoc_motion/tracks_global.jsonl"
COURT = "/tmp/cba_c/tracklets_court.jsonl"
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 32) if os.path.exists("/System/Library/Fonts/Supplemental/Arial.ttf") else ImageFont.load_default()

groups = defaultdict(list)
for l in open(TRACKS):
    r = json.loads(l); groups[r["global_id"]].append(r)
# court 字段（含 bbox）：tracklet_key -> 所有行
cm = defaultdict(list)
for l in open(COURT):
    r = json.loads(l); cm[f"{r['shot_id']}:{r['tracklet_id']}"].append(r)

for GID in [36, 91]:
    members = sorted(groups[GID], key=lambda m: m["start_frame"])
    imgdir = Path(f"/tmp/cba_c/gid{GID}_frames")
    imgdir.mkdir(exist_ok=True)
    for i, m in enumerate(members):
        mf = (m["start_frame"] + m["end_frame"]) // 2
        raw = imgdir / f"raw{i:02d}.png"
        out = imgdir / f"{i:02d}.png"
        subprocess.run(["ffmpeg", "-y", "-i", VIDEO, "-vf", f"select=eq(n\\,{mf})",
                        "-vsync", "vfr", "-frames:v", "1", str(raw)], capture_output=True)
        if not raw.exists():
            continue
        # 找最接近 mf 的 court 行（含 bbox）
        rows = sorted(cm.get(m["tracklet_key"], []), key=lambda r: r["frame_idx"])
        mid_row = min(rows, key=lambda r: abs(r["frame_idx"] - mf)) if rows else None
        img = Image.open(raw).convert("RGB")
        d = ImageDraw.Draw(img)
        if mid_row:
            d.rectangle([mid_row["x1"], mid_row["y1"], mid_row["x2"], mid_row["y2"]],
                        outline=(0, 255, 0), width=6)
            d.rectangle([mid_row["x1"], max(0, mid_row["y1"]-40), mid_row["x1"]+320, mid_row["y1"]], fill=(0,0,0))
            d.text((mid_row["x1"]+8, max(0, mid_row["y1"]-34)), m["tracklet_key"], fill=(0,255,0), font=FONT)
        img.save(out)
        raw.unlink(missing_ok=True)
    lines = []
    for i in range(len(members)):
        lines.append(f"file '{i:02d}.png'")
        lines.append("duration 1")
    lines.append(f"file '{len(members)-1:02d}.png'")
    lst = imgdir / "list.txt"
    lst.write_text("\n".join(lines) + "\n")
    mp4 = f"/tmp/cba_c/gid{GID}_slideshow.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-vf", "scale=1280:720", "-vsync", "vfr", "-pix_fmt", "yuv420p", mp4],
                   capture_output=True)
    print(f"gid{GID}: {len(members)} tracklets -> {mp4} ({os.path.getsize(mp4)//1024}KB)", flush=True)
