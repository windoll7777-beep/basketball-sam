"""Phase 1 — tracks.jsonl → MOT challenge 格式 (gt.txt / tracks.txt)。

MOT 格式每行: frame,id,x,y,w,h,conf,cls,vis  (frame 1-indexed, 浮点)
- gt.txt: conf=-1, cls=1, vis=1 (GT 不评 conf/vis)
- tracks.txt: conf=检测分, cls=1, vis=1

只保留 player 类 (referee/ball 过滤) —— 它们不是 id 互换痛点。

Env:
    MOT_IN      input tracks.jsonl
    MOT_OUT     output txt (gt 或 tracks)
    MOT_IS_GT   1 = 生成 GT 格式 (conf=-1), 0 = 生成 tracks 格式 (保留 conf)
    MOT_CLS     要保留的 cls, default "player"
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

IN = Path(os.environ.get("MOT_IN", "runs/cba2_occ_rec2/tracks.jsonl"))
OUT = Path(os.environ.get("MOT_OUT", "/tmp/mot/tracks.txt"))
IS_GT = os.environ.get("MOT_IS_GT", "0") in ("1", "true", "True")
KEEP_CLS = os.environ.get("MOT_CLS", "player")


def main() -> int:
    if not IN.exists():
        print(f"in not found: {IN}", file=sys.stderr); return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    ids_seen: set[int] = set()
    with OUT.open("w") as f, IN.open() as fin:
        for line in fin:
            r = json.loads(line)
            if r.get("cls") != KEEP_CLS:
                continue
            frame = int(r["frame_idx"]) + 1  # MOT 1-indexed
            oid = int(r["obj_id"])
            x = float(r["x1"]); y = float(r["y1"])
            w = float(r["x2"]) - x; h = float(r["y2"]) - y
            conf = -1.0 if IS_GT else float(r.get("score", 1.0))
            cls = 1; vis = 1.0
            f.write(f"{frame},{oid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},{cls},{vis}\n")
            n += 1; ids_seen.add(oid)

    print(f"wrote {n} rows ({len(ids_seen)} ids) -> {OUT} (is_gt={IS_GT})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
