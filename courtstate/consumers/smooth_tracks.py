"""EWMA box smoother for tracks.jsonl — flattens per-frame jitter & cross-player switches.

Reads a tracks.jsonl, applies exponential moving average to each tracklet's box
coords (x1,y1,x2,y2). When two consecutive frames of the same id jump more than
BREAK_PX apart (a cross-player id switch), the EWMA resets so we never blend two
different players into one smeared box.

Env:
  SMOOTH_IN       input tracks.jsonl
  SMOOTH_OUT      output smoothed tracks.jsonl
  SMOOTH_ALPHA    EWMA factor, default 0.4 (lower=smoother/laggier)
  SMOOTH_BREAK_PX center jump that resets the filter, default 120

Output: same schema as input, only x1/y1/x2/y2 (and derived cx/cy/area) replaced.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

IN = Path(os.environ.get("SMOOTH_IN", "/tmp/ab_reid_exp2/tracks.jsonl"))
OUT = Path(os.environ.get("SMOOTH_OUT", "/tmp/ab_reid_exp2_smooth.jsonl"))
ALPHA = float(os.environ.get("SMOOTH_ALPHA", "0.4"))
BREAK_PX = float(os.environ.get("SMOOTH_BREAK_PX", "120"))


def ewma(prev: float, new: float) -> float:
    return ALPHA * new + (1 - ALPHA) * prev


def main() -> None:
    by_id: dict[int, list[dict]] = defaultdict(list)
    with IN.open() as f:
        for line in f:
            r = json.loads(line)
            by_id[r["obj_id"]].append(r)

    smoothed: list[dict] = []
    for oid, rows in by_id.items():
        rows.sort(key=lambda r: r["frame_idx"])
        state = None  # [x1,y1,x2,y2]; None = reset
        for r in rows:
            x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if state is not None:
                sx1, sy1, sx2, sy2 = state
                scx, scy = (sx1 + sx2) / 2, (sy1 + sy2) / 2
                if ((cx - scx) ** 2 + (cy - scy) ** 2) ** 0.5 > BREAK_PX:
                    state = None  # cross-player switch — reset, don't smear
            if state is None:
                state = [x1, y1, x2, y2]
            else:
                state = [ewma(state[i], v) for i, v in enumerate((x1, y1, x2, y2))]
            s1, s2, s3, s4 = state
            r = dict(r)
            r["x1"], r["y1"], r["x2"], r["y2"] = int(s1), int(s2), int(s3), int(s4)
            r["cx"], r["cy"] = (s1 + s3) / 2, (s2 + s4) / 2
            r["area"] = (s3 - s1) * (s4 - s2)
            smoothed.append(r)

    smoothed.sort(key=lambda r: (r["frame_idx"], r["obj_id"]))
    with OUT.open("w") as f:
        for r in smoothed:
            f.write(json.dumps(r) + "\n")
    print(f"smoothed {len(smoothed)} rows -> {OUT} (alpha={ALPHA}, break={BREAK_PX})")


if __name__ == "__main__":
    main()
