"""单组高清接触印片。QA_VIEW_GID 指定 global_id。"""
from __future__ import annotations
import json, math, os, subprocess, sys
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

TRACKS = "/tmp/cba_c/assoc_motion/tracks_global.jsonl"
COURT = "/tmp/cba_c/tracklets_court.jsonl"
VIDEO = os.environ.get("QA_VIEW_VIDEO", "cba_test3.mp4")
GID = int(os.environ.get("QA_VIEW_GID", "36"))
OUT = os.environ.get("QA_VIEW_OUT", f"/tmp/cba_c/qa_gid{GID}.png")
FONT = ImageFont.load_default()

groups = defaultdict(list)
for l in open(TRACKS):
    r = json.loads(l); groups[r["global_id"]].append(r)
members = groups.get(GID, [])
assert members, f"gid {GID} not found"

cm = defaultdict(list)
for l in open(COURT):
    r = json.loads(l); cm[f"{r['shot_id']}:{r['tracklet_id']}"].append(r)

CELL = 480
ncols = min(len(members), 6)
nrows = math.ceil(len(members) / ncols)
sheet = Image.new("RGB", (ncols * CELL, nrows * CELL + 40), (17, 24, 39))
d = ImageDraw.Draw(sheet)
d.text((8, 4), f"gid={GID} {len(members)} tracklets", fill="yellow", font=FONT)

for i, m in enumerate(members):
    mf = (m["start_frame"] + m["end_frame"]) // 2
    tmp = f"/tmp/_g{GID}_{i}.png"
    subprocess.run(["ffmpeg", "-y", "-i", VIDEO, "-vf", f"select=eq(n\\,{mf})",
                    "-vsync", "vfr", "-frames:v", "1", tmp], capture_output=True)
    if os.path.exists(tmp):
        img = Image.open(tmp).convert("RGB").resize((CELL - 4, CELL - 30))
        dd = ImageDraw.Draw(img)
        # 找中段帧对应 bbox（从 court json 该帧该 tracklet 的 x1/y1/x2/y2）
        k = m["tracklet_key"]
        rows = sorted(cm.get(k, []), key=lambda r: r["frame_idx"])
        mid_row = None
        if rows:
            # 找最接近 mf 的帧
            mid_row = min(rows, key=lambda r: abs(r["frame_idx"] - mf))
        # 画 bbox（原图坐标 → 缩放到 CELL）
        if mid_row:
            sx = (CELL - 4) / 1280
            sy = (CELL - 30) / 720
            bx1 = int(mid_row["x1"] * sx); by1 = int(mid_row["y1"] * sy)
            bx2 = int(mid_row["x2"] * sx); by2 = int(mid_row["y2"] * sy)
            dd.rectangle([bx1, by1, bx2, by2], outline=(0, 255, 0), width=3)
        c = f"c({mid_row['court_x']:.0f},{mid_row['court_y']:.0f})" if mid_row and mid_row.get("court_x") is not None else "c(null)"
        dd.text((6, 4), f"{k} f{mf} {c}", fill="lime", font=FONT)
        col, row = i % ncols, i // ncols
        sheet.paste(img, (col * CELL + 2, row * CELL + 35))
    if os.path.exists(tmp):
        os.unlink(tmp)
sheet.save(OUT)
print(f"gid{GID}: {len(members)} tracklets -> {OUT} {sheet.size}", flush=True)
