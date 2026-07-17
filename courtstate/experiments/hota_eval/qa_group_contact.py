"""Phase D QA 工具：按 global_id 分组抽代表帧，人工审是否同人。

motion-only baseline（更干净，无 court 黑盒干扰）的 tracks_global.jsonl。
每组 global_id 抽所有 tracklet 的中段帧，画框 + id + court 坐标，拼接触印片。
人工看：同组 tracklet 是否真同一人（位置/球衣/court 坐标连续）。

Env:
  QA_VIEW_TRACKS  tracks_global.jsonl
  QA_VIEW_COURT   tracklets_court.jsonl（court 坐标源）
  QA_VIEW_VIDEO   source video
  QA_VIEW_OUT     contact png
  QA_VIEW_TOP     只看 tracklet 数 >= N 的 global_id（合并组），default 2
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TRACKS = Path(os.environ.get("QA_VIEW_TRACKS", "/tmp/cba_c/assoc/tracks_global.jsonl"))
COURT = Path(os.environ.get("QA_VIEW_COURT", "/tmp/cba_c/tracklets_court.jsonl"))
VIDEO = Path(os.environ.get("QA_VIEW_VIDEO", "courtstate/experiments/hota_eval/cba_test3.mp4"))
OUT = Path(os.environ.get("QA_VIEW_OUT", "/tmp/cba_c/qa_group_contact.png"))
TOP = int(os.environ.get("QA_VIEW_TOP", "2"))
FONT = ImageFont.load_default()


def load_groups(tracks_path: Path) -> dict[int, list[dict]]:
    """global_id -> [summary rows]."""
    groups: dict[int, list[dict]] = defaultdict(list)
    for l in tracks_path.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        groups[r["global_id"]].append(r)
    return groups


def load_court(court_path: Path) -> dict[str, dict]:
    """tracklet_key -> middle row with bbox and court coordinates."""
    by_key_mid: dict[str, list] = {}
    for l in court_path.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        k = f"{r['shot_id']}:{r['tracklet_id']}"
        by_key_mid.setdefault(k, []).append(r)
    out = {}
    for k, rows in by_key_mid.items():
        rows.sort(key=lambda r: r["frame_idx"])
        mid = rows[len(rows) // 2]
        out[k] = mid
    return out


def extract_frame(video: Path, frame_idx: int, tmp: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video), "-vf", f"select=eq(n\\,{frame_idx})",
         "-vsync", "vfr", "-frames:v", "1", str(tmp)],
        capture_output=True,
    )
    return tmp.exists()


def main() -> int:
    groups = load_groups(TRACKS)
    court = load_court(COURT)
    # 只看合并组（>= TOP tracklet）
    multi = {g: members for g, members in groups.items() if len(members) >= TOP}
    print(f"total globals={len(groups)} merged(>={TOP} tracklets)={len(multi)}", flush=True)

    # 每个合并组抽每 tracklet 中段帧
    CELL_W, CELL_H = 360, 240
    tmp = Path("/tmp/_qa_view.png")
    sheets = []
    for gid, members in sorted(multi.items()):
        # 每组一行
        shots = sorted(set(m["shot_id"] for m in members))
        n_cells = len(members)
        sheet = Image.new("RGB", (n_cells * CELL_W, CELL_H + 40), (17, 24, 39))
        d = ImageDraw.Draw(sheet)
        d.text((8, 4), f"global_id={gid} ({len(members)} tracklets, shots {shots})", fill="yellow", font=FONT)
        for ci, m in enumerate(members):
            mid_frame = (m["start_frame"] + m["end_frame"]) // 2
            if extract_frame(VIDEO, mid_frame, tmp):
                img = Image.open(tmp).convert("RGB").resize((CELL_W - 4, CELL_H - 20))
                dd = ImageDraw.Draw(img)
                mid = court.get(m["tracklet_key"])
                cx = mid.get("court_x") if mid else None
                cy = mid.get("court_y") if mid else None
                if mid:
                    sx = (CELL_W - 4) / 1280
                    sy = (CELL_H - 20) / 720
                    box = [int(mid[k] * scale) for k, scale in (("x1", sx), ("y1", sy), ("x2", sx), ("y2", sy))]
                    dd.rectangle(box, outline="lime", width=3)
                cstr = f"c({cx:.0f},{cy:.0f})" if cx is not None else "c(null)"
                dd.text((6, 4), f"{m['tracklet_key']} f{mid_frame} {cstr}", fill="lime", font=FONT)
                sheet.paste(img, (ci * CELL_W + 2, 30))
        sheets.append(sheet)
    tmp.unlink(missing_ok=True)

    if not sheets:
        print("no merged groups", flush=True)
        return 0
    total_h = sum(s.height for s in sheets) + 20
    max_w = max(s.width for s in sheets)
    canvas = Image.new("RGB", (max_w, total_h), (10, 10, 10))
    y = 0
    for s in sheets:
        canvas.paste(s, (0, y))
        y += s.height + 4
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(f"-> {OUT} ({len(sheets)} groups)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
