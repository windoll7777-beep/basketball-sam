"""Extract per-tracklet jersey-region crops for number reading.

For each tracklet, pick the top-K detection-score rows (score is a rough
proxy for unobstructed, well-resolved observations), crop the chest/back
band of the box (where jersey numbers live), upscale 3x, and write a
manifest. Numbers on CBA jerseys at 720p are ~20-40px; the crop targets
that band only, not the full body.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-tracklet", type=int, default=3)
    parser.add_argument("--spread", action="store_true",
                        help="bucket rows by time into per-tracklet bins and take the "
                             "best-score row per bin, instead of the global top-K; "
                             "spreads views so a readable back angle is more likely")
    parser.add_argument("--top-frac", type=float, default=0.05)
    parser.add_argument("--bottom-frac", type=float, default=0.60)
    parser.add_argument("--upscale", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    by_track: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for line in args.tracklets.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_track[(int(row.get("shot_id", 0)), int(row.get("tracklet_id", row.get("obj_id"))))].append(row)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.video}")

    crops_dir = args.output / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (shot_id, tracklet_id), rows in sorted(by_track.items()):
        if args.spread and len(rows) > args.per_tracklet:
            rows.sort(key=lambda row: int(row["video_frame_idx"]))
            bins = [[] for _ in range(args.per_tracklet)]
            lo = int(rows[0]["video_frame_idx"])
            hi = int(rows[-1]["video_frame_idx"])
            span = max(1, hi - lo + 1)
            for row in rows:
                idx = min(args.per_tracklet - 1, (int(row["video_frame_idx"]) - lo) * args.per_tracklet // span)
                bins[idx].append(row)
            picked = [max(bin_rows, key=lambda row: float(row.get("score", 0.0))) for bin_rows in bins if bin_rows]
        else:
            rows.sort(key=lambda row: float(row.get("score", 0.0)), reverse=True)
            picked = rows[: args.per_tracklet]
        for rank, row in enumerate(picked, 1):
            frame_idx = int(row["video_frame_idx"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"cannot decode frame {frame_idx}")
            height, width = frame.shape[:2]
            x1, x2 = max(0, int(row["x1"])), min(width, int(row["x2"]))
            y1 = max(0, int(int(row["y1"]) + (int(row["y2"]) - int(row["y1"])) * args.top_frac))
            y2 = min(height, int(int(row["y1"]) + (int(row["y2"]) - int(row["y1"])) * args.bottom_frac))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            crop = cv2.resize(crop, (crop.shape[1] * args.upscale, crop.shape[0] * args.upscale), interpolation=cv2.INTER_CUBIC)
            name = f"{shot_id}-{tracklet_id}-r{rank}.jpg"
            cv2.imwrite(str(crops_dir / name), crop)
            manifest.append(
                {
                    "tracklet_key": f"{shot_id}:{tracklet_id}",
                    "frame_idx": frame_idx,
                    "score": float(row.get("score", 0.0)),
                    "team": row.get("team"),
                    "crop": f"crops/{name}",
                    "box": [int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])],
                }
            )
    cap.release()
    (args.output / "jersey-crops.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest))
    print(json.dumps({"tracklets": len(by_track), "crops": len(manifest)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
