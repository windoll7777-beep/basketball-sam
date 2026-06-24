"""Pull SAM3 results from AutoDL and render overlay video for visual review.

Usage:
  python3 -m courtstate.consumers.sam3_overlay \
      --video /Users/d0ng/Desktop/Summer\ project/X2\ Courtstat\ v1/Test1.mov \
      --tracks /tmp/sam3_results/referee/tracks.jsonl \
      --out /tmp/sam3_overlay_referee.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

COLOR_MAP = {
    "referee": (255, 0, 0),
    "player_red": (0, 0, 255),
    "player_white": (0, 255, 0),
}


def load_tracks(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def by_frame_idx(dets: list[dict]) -> dict[int, list[dict]]:
    b: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        b[int(d["frame_idx"])].append(d)
    return b


def temporal_smooth_tracks(tracks: list[dict], n_frames: int,
                           window: int = 7, gap_fill: int = 30) -> list[dict]:
    """Per-obj_id temporal median + linear interpolation.

    1. Group by obj_id, sort by frame.
    2. Rolling-median (window=7) on [cx, cy, w, h] -> kills outlier masks.
    3. Linear-interpolate gaps up to `gap_fill` frames -> kills disappear/reappear blink.

    Returns new list of dicts with smoothed x1,y1,x2,y2 (score preserved from source).
    """
    by_oid: dict[int, list[dict]] = defaultdict(list)
    for d in tracks:
        by_oid[int(d["obj_id"])].append(d)
    out: list[dict] = []
    half = window // 2
    for oid, recs in by_oid.items():
        recs.sort(key=lambda r: int(r["frame_idx"]))
        frames = np.array([int(r["frame_idx"]) for r in recs], dtype=np.int64)
        cxs = np.array([(r["x1"] + r["x2"]) / 2 for r in recs], dtype=np.float64)
        cys = np.array([(r["y1"] + r["y2"]) / 2 for r in recs], dtype=np.float64)
        ws = np.array([r["x2"] - r["x1"] for r in recs], dtype=np.float64)
        hs = np.array([r["y2"] - r["y1"] for r in recs], dtype=np.float64)

        def med_filt(a: np.ndarray) -> np.ndarray:
            out = a.copy()
            for i in range(len(a)):
                lo, hi = max(0, i - half), min(len(a), i + half + 1)
                out[i] = np.median(a[lo:hi])
            return out

        cxs_s = med_filt(cxs); cys_s = med_filt(cys)
        ws_s = med_filt(ws); hs_s = med_filt(hs)

        all_frames = np.arange(int(frames[0]), min(int(frames[-1]) + 1, n_frames))
        out_cx = np.interp(all_frames, frames, cxs_s)
        out_cy = np.interp(all_frames, frames, cys_s)
        out_w = np.interp(all_frames, frames, ws_s)
        out_h = np.interp(all_frames, frames, hs_s)

        src_lookup = {int(r["frame_idx"]): r for r in recs}
        last_src = recs[0]
        for i, fi in enumerate(all_frames):
            if fi in src_lookup:
                last_src = src_lookup[fi]
            else:
                prev_fi = int(frames[np.searchsorted(frames, fi, side="right") - 1]) \
                    if np.searchsorted(frames, fi, side="right") > 0 else int(frames[0])
                nxt_idx = np.searchsorted(frames, fi, side="left")
                if nxt_idx < len(frames) and int(frames[nxt_idx]) - fi > gap_fill:
                    continue
            cx, cy, w, h = out_cx[i], out_cy[i], out_w[i], out_h[i]
            x1 = int(round(cx - w / 2)); y1 = int(round(cy - h / 2))
            x2 = int(round(cx + w / 2)); y2 = int(round(cy + h / 2))
            d = dict(last_src)
            d["frame_idx"] = int(fi)
            d["x1"], d["y1"], d["x2"], d["y2"] = x1, y1, x2, y2
            out.append(d)
    return out


def render(video_path: Path, tracks: list[dict], out_path: Path, fps: float | None = None,
           smooth: float = 0.0) -> None:
    dets_by_f = by_frame_idx(tracks)
    # ponytail: EMA smoothing per obj_id to kill per-frame bbox jitter. Keyed by obj_id only;
    # if same id disappears and reappears N frames later, we reuse last known box (mild leak, acceptable
    # for review). Upgrade to IoU-based track matching if jitter persists after 0.5.
    prev_box: dict[int, tuple[int, int, int, int]] = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fourcc = cv2.VideoWriter_fourcc(*"avc1")  # ponytail: H.264 for macOS QuickTime/Preview
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for d in dets_by_f.get(fi, []):
            color = COLOR_MAP.get(d["cls"], (255, 255, 255))
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            oid = int(d["obj_id"])
            if smooth > 0 and oid in prev_box:
                px1, py1, px2, py2 = prev_box[oid]
                x1 = int(round(x1 * (1 - smooth) + px1 * smooth))
                y1 = int(round(y1 * (1 - smooth) + py1 * smooth))
                x2 = int(round(x2 * (1 - smooth) + px2 * smooth))
                y2 = int(round(y2 * (1 - smooth) + py2 * smooth))
            if smooth > 0:
                prev_box[oid] = (x1, y1, x2, y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{d['cls']} #{d['obj_id']} {d['score']:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        writer.write(frame)
        fi += 1
    cap.release()
    writer.release()
    print(f"wrote {out_path}: {fi} frames @ {W}x{H} {fps}fps", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--tracks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--area-outlier-mult", type=float, default=0.0,
                    help="drop dets whose area > mult * per-obj_id median area (0=off, 3.0=recommended)")
    ap.add_argument("--min-score", type=float, default=0.0, help="filter detections below this score")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="EMA factor for bbox smoothing (0=off, 0.3=light, 0.6=strong)")
    ap.add_argument("--temporal", type=int, default=0,
                    help="temporal smoothing window (0=off, 7=recommended) + gap-fill interpolation")
    ap.add_argument("--gap-fill", type=int, default=30,
                    help="max gap to interpolate (frames), only with --temporal")
    args = ap.parse_args()
    tracks = load_tracks(args.tracks)
    if args.min_score > 0:
        before = len(tracks)
        tracks = [d for d in tracks if d.get("score", 0) >= args.min_score]
        print(f"score filter >={args.min_score}: {before} -> {len(tracks)}", flush=True)
    if args.area_outlier_mult > 0:
        # ponytail: SAM3 multiplex periodically emits a wild mask covering half the frame.
        # Kill per-obj_id dets whose area > mult * median. mult=3 keeps 99% of real dets.
        from statistics import median
        from collections import defaultdict
        per_oid = defaultdict(list)
        for d in tracks:
            a = (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
            d["_area"] = a
            per_oid[int(d["obj_id"])].append(a)
        med = {oid: median(areas) for oid, areas in per_oid.items() if areas}
        before = len(tracks)
        kept = []
        for d in tracks:
            oid = int(d["obj_id"])
            if oid in med and d["_area"] > args.area_outlier_mult * med[oid]:
                continue
            kept.append(d)
        tracks = kept
        print(f"area outlier mult={args.area_outlier_mult}: {before} -> {len(tracks)}", flush=True)
    print(f"loaded {len(tracks)} detections from {args.tracks}", flush=True)
    if args.temporal > 0:
        cap = cv2.VideoCapture(str(args.video))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        before = len(tracks)
        tracks = temporal_smooth_tracks(tracks, n_frames,
                                        window=args.temporal, gap_fill=args.gap_fill)
        print(f"temporal window={args.temporal} gap_fill={args.gap_fill}: "
              f"{before} -> {len(tracks)}", flush=True)
    render(args.video, tracks, args.out, args.fps, args.smooth)
    return 0


if __name__ == "__main__":
    sys.exit(main())