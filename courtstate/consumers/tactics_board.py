"""2D tactics board: per-frame court homography + SAM3 tracks.

Pipeline:
  - CourtDetector detects frame->template H per frame (with LK fallback).
  - SAM3 player tracks (cx, cy in frame px) projected onto NBA half-court canvas.

Usage:
  python3 -m courtstate.consumers.tactics_board \
      --tracks-dir /tmp/sam3_results \
      --out /tmp/tactics.mp4 \
      --video "/Users/d0ng/Desktop/Summer project/X2 Courtstat v1/Test1.mov"
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from courtstate.consumers.court_detector import (
    COURT_H, COURT_W, COURT_H_FT, COURT_W_FT, PX_PER_FT,
    CourtDetector,
)

CLS_COLOR = {
    "referee":                (200, 200, 200),
    "player in red jersey":   (60, 60, 230),
    "player in white jersey": (230, 230, 230),
}
TRAIL_LEN = 60


def load_all_tracks(tracks_dir: Path) -> list[dict]:
    out: list[dict] = []
    for sub in sorted(tracks_dir.iterdir()):
        tf = sub / "tracks.jsonl"
        if not tf.exists():
            continue
        with tf.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def draw_court(canvas: np.ndarray) -> None:
    canvas[:] = (95, 110, 70)
    cv2.rectangle(canvas, (0, 0), (COURT_W - 1, COURT_H - 1), (255, 255, 255), 3)
    bb_y = int(4 * PX_PER_FT)
    cv2.line(canvas, (COURT_W // 2 - 150, bb_y), (COURT_W // 2 + 150, bb_y),
             (255, 255, 255), 3)
    cv2.circle(canvas, (COURT_W // 2, int(5.25 * PX_PER_FT)), 8, (255, 255, 255), 3)
    key_top = int(4 * PX_PER_FT)
    key_bot = int((4 + 19) * PX_PER_FT)
    key_left = int((COURT_W_FT / 2 - 8) * PX_PER_FT)
    key_right = int((COURT_W_FT / 2 + 8) * PX_PER_FT)
    cv2.rectangle(canvas, (key_left, key_top), (key_right, key_bot), (255, 255, 255), 3)
    cv2.ellipse(canvas, (COURT_W // 2, int(5.25 * PX_PER_FT)),
                (int(23.75 * PX_PER_FT), int(23.75 * PX_PER_FT)),
                0, 180 - 60, 180 + 60, (255, 255, 255), 3)
    cv2.ellipse(canvas, (COURT_W // 2, COURT_H),
                (int(6 * PX_PER_FT), int(6 * PX_PER_FT)),
                0, 180, 360, (255, 255, 255), 3)


def by_frame(dets: list[dict]) -> dict[int, list[dict]]:
    b: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        b[int(d["frame_idx"])].append(d)
    return b


def project_point(H: np.ndarray, x: float, y: float) -> tuple[int, int]:
    src = np.array([x, y, 1.0], dtype=np.float64)
    dst = H @ src
    dst = dst / dst[2]
    return int(round(dst[0])), int(round(dst[1]))


def render_tactics(video_path: Path, tracks: list[dict], out_path: Path,
                   fps: float | None = None) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    court_canvas = np.zeros((COURT_H, COURT_W, 3), dtype=np.uint8)
    draw_court(court_canvas)

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (COURT_W, COURT_H))

    detector = CourtDetector()
    trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
    by_f = by_frame(tracks)
    max_fi = max(by_f.keys()) if by_f else 0
    ok_count = 0
    total = 0

    for fi in range(max_fi + 1):
        ok, frame = cap.read()
        H = detector.compute_homography(frame) if ok else None
        total += 1
        if H is not None:
            ok_count += 1
        frame_img = court_canvas.copy()
        for oid, pts in trails.items():
            if len(pts) >= 2:
                for i in range(1, len(pts)):
                    cv2.line(frame_img, pts[i - 1], pts[i],
                             (180, 180, 180), 1, cv2.LINE_AA)
        if H is not None:
            for d in by_f.get(fi, []):
                px, py = project_point(H, float(d["cx"]), float(d["cy"]))
                oid = int(d["obj_id"])
                color = CLS_COLOR.get(d["cls"], (255, 255, 255))
                trails[oid].append((px, py))
                if len(trails[oid]) > TRAIL_LEN:
                    trails[oid].pop(0)
                cv2.circle(frame_img, (px, py), 7, color, -1, cv2.LINE_AA)
                cv2.circle(frame_img, (px, py), 7, (40, 40, 40), 1, cv2.LINE_AA)
                cv2.putText(frame_img, str(oid), (px + 9, py - 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        writer.write(frame_img)
    cap.release()
    writer.release()
    print(f"wrote {out_path}: {max_fi + 1} frames @ {COURT_W}x{COURT_H} {fps}fps "
          f"(homography: {ok_count}/{total})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-dir", required=True, type=Path)
    ap.add_argument("--video", type=Path,
                    default=Path("/Users/d0ng/Desktop/Summer project/X2 Courtstat v1/Test1.mov"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args()

    tracks = load_all_tracks(args.tracks_dir)
    print(f"loaded {len(tracks)} detections from {args.tracks_dir}", flush=True)
    if not tracks:
        return 1
    render_tactics(args.video, tracks, args.out, args.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
