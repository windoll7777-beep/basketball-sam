"""Render identity overlay video: boxes colored by team, labeled with identity label.

Based on consumers/overlay_tracks.py but reads a precomputed `label` field
("A22" confirmed, "Au37" undecided) so identities survive verbatim.

Env:
  OVERLAY_VIDEO   source video
  OVERLAY_TRACKS  identity tracks jsonl (frame_idx, x1..y2, team, label)
  OVERLAY_OUT     output mp4
  OVERLAY_MAX_FRAMES  0=all
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2

TEAM_COLOR = {"A": (0, 0, 255), "B": (255, 128, 0)}  # red / blue (BGR)
UNDECIDED_SAT = 0.45  # undecided labels get a dimmer box


def dim(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(int(c * UNDECIDED_SAT + 255 * (1 - UNDECIDED_SAT) * 0.4) for c in color)


def main() -> int:
    video = Path(os.environ["OVERLAY_VIDEO"])
    tracks = Path(os.environ["OVERLAY_TRACKS"])
    out = Path(os.environ["OVERLAY_OUT"])
    max_frames = int(os.environ.get("OVERLAY_MAX_FRAMES", "0"))

    by_frame: dict[int, list[dict]] = defaultdict(list)
    with tracks.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_frame[row["frame_idx"]].append(row)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"writing {w}x{h}@{fps:.0f} -> {out}", flush=True)

    fi = 0
    drawn = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames and fi >= max_frames:
            break
        for d in by_frame.get(fi, []):
            x1, y1, x2, y2 = (int(d[k]) for k in ("x1", "y1", "x2", "y2"))
            label = d["label"]
            undecided = "u" in label[1:2]
            if undecided:
                label = "?"  # 未决统一显示 ?，避免 Au07 这类标签随轨迹漂移在多人身上"乱串"
            col = TEAM_COLOR.get(d.get("team", ""), (0, 255, 0))
            if undecided:
                col = dim(col)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255) if undecided else (0, 0, 0), 2, cv2.LINE_AA)
            drawn += 1
        writer.write(frame)
        fi += 1
    cap.release()
    writer.release()
    print(json.dumps({"frames": fi, "drawn": drawn}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
