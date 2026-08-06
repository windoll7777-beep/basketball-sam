"""Overlay tracks.jsonl onto source video → watchable mp4.

Env:
  OVERLAY_VIDEO   source video
  OVERLAY_TRACKS  tracks.jsonl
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

VIDEO = Path(os.environ.get("OVERLAY_VIDEO", "/tmp/refs/Basketball_Project/input_video/testing.mp4"))
TRACKS = Path(os.environ.get("OVERLAY_TRACKS", "/tmp/rfdetr_198_tracks.jsonl"))
OUT = Path(os.environ.get("OVERLAY_OUT", "/tmp/overlay.mp4"))
MAX_FRAMES = int(os.environ.get("OVERLAY_MAX_FRAMES", "0"))

# Distinct color per player id, referee yellow, ball red.
PLAYER_PALETTE = [
    (0, 255, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255), (0, 255, 255),
    (255, 255, 0), (0, 128, 255), (203, 192, 255), (180, 105, 255), (128, 0, 128),
]
REFEREE_COLOR = (0, 200, 255)
BALL_COLOR = (0, 0, 255)


def load_by_frame(path: Path) -> dict[int, list[dict]]:
    by: dict[int, list[dict]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            by[json.loads(line)["frame_idx"]].append(json.loads(line))
    return by


def color_for(obj_id: int, cls: str, team: str = "",
              decision_tier: str = "") -> tuple[int, int, int]:
    if cls in ("referee",):
        return REFEREE_COLOR
    if cls in ("ball", "basketball"):
        return BALL_COLOR
    if decision_tier == "pending":
        return (140, 140, 140)
    # ponytail: team-aware colouring (A=red, B=blue) when team clustering output is fed;
    # falls back to id palette for plain tracks.jsonl without a team field.
    if team == "A":
        return (0, 0, 255)  # red (BGR)
    if team == "B":
        return (255, 128, 0)  # blue (BGR)
    if team == "U":
        return (140, 140, 140)  # gray: unreviewed / no identity assignment
    return PLAYER_PALETTE[obj_id % len(PLAYER_PALETTE)]


def main() -> int:
    by_frame = load_by_frame(TRACKS)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, fps, (w, h))
    print(f"writing {w}x{h}@{fps:.0f} -> {OUT}")

    fi = 0
    counts = defaultdict(int)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if MAX_FRAMES and fi >= MAX_FRAMES:
            break
        for d in by_frame.get(fi, []):
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            cls = d["cls"]
            oid = d["obj_id"]
            team = d.get("team", "")
            decision_tier = d.get("decision_tier", "")
            col = color_for(oid, cls, team, decision_tier)
            display_id = d.get("jersey_number")
            if display_id is None:
                display_id = oid
            if cls == "player" and team:
                display_id = f"{team}{display_id}"  # show team prefix when available
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            if cls in ("player", "referee"):
                label = f"{cls[:3].upper()}{display_id}"
            else:
                label = "BALL"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            counts[cls] += 1
        writer.write(frame)
        fi += 1
    cap.release()
    writer.release()
    print(f"frames={fi} drawn={dict(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
