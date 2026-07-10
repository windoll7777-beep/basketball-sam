"""从清非球员后的 per-clip gt 重新拼 combined GT。

帧偏移按每个 clip 的 gt.txt 最大帧号动态累计，不假设每段都是 100 帧。
tracks (predictions) 的 combined 不动 — tracker 原样输出保留。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GT_ROOT", "/tmp/cba_tracking_cycle/gt/v1"))
CLIPS = ["clip1", "clip2", "clip3"]


def main() -> int:
    comb_gt = ROOT / "combined" / "gt" / "gt.txt"
    raw = comb_gt.with_suffix(".txt.raw")
    if not raw.exists() and comb_gt.exists():
        shutil.copy2(comb_gt, raw)
    out = []
    offset = 0
    for clip in CLIPS:
        gt = (ROOT / clip / "gt" / "gt.txt").read_text().splitlines()
        clip_frames = []
        for line in gt:
            parts = line.split(",")
            if len(parts) < 2:
                continue
            frame = int(parts[0])
            clip_frames.append(frame)
            parts[0] = str(frame + offset)
            out.append(",".join(parts))
        offset += max(clip_frames, default=0)
    comb_gt.write_text("\n".join(out) + "\n")
    print(f"combined GT rebuilt: {len(out)} lines (raw backup: {raw.name})", flush=True)

    # tracks combined 同样按 offset 重对齐? 不 — tracks 不动，保持原样。
    # 但 combined tracks.txt 帧号也得是 1-300，验证一下是否已是。
    tracks = ROOT / "trackers" / "cba2_occ_rec2" / "data" / "combined.txt"
    if tracks.exists():
        tl = tracks.read_text().splitlines()
        fr = [int(l.split(",")[0]) for l in tl if l and len(l.split(",")) > 1]
        if fr:
            print(f"combined tracks frame range: {min(fr)}-{max(fr)} (未动，保留原样)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
