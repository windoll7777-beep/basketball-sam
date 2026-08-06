"""Crop jersey bands for temporal-pair sides with readability-first frame selection.

Unlike crop_temporal_jersey_crops.py (score-ranked, ~8/side), this ranks each
time bucket by **box height** — the strongest cheap proxy for number
readability (closer player = larger digits) — and covers more buckets, so the
VLM gets the best-readable frames of the whole segment instead of a diluted
uniform sample.  Crops come straight from the local source video; ledger
frame_idx is the video frame index (verified against materialized crops).

Output manifest is compatible with read_jersey_numbers.py
(``tracklet_key`` = ``<game>::<review_id>::<side>``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pick_readable_frames(observations: list[dict], per_side: int, scores: dict[int, float] | None = None) -> list[dict]:
    """Time-bucket the segment; per bucket pick the best-scoring observation.

    Ranked by ``scores[frame_idx]`` when given (e.g. pose back-facing score),
    falling back to box height.
    """
    obs = sorted(observations, key=lambda r: r["frame_idx"])
    if not obs:
        return []

    def rank_key(ob: dict):
        if scores is not None:
            return (scores.get(ob["frame_idx"], 0.0), ob.get("score", 0))
        return (ob["y2"] - ob["y1"], ob.get("score", 0))

    span = max(1, obs[-1]["frame_idx"] - obs[0]["frame_idx"] + 1)
    buckets: dict[int, dict] = {}
    for ob in obs:
        b = min(per_side - 1, (ob["frame_idx"] - obs[0]["frame_idx"]) * per_side // span)
        cur = buckets.get(b)
        if cur is None or rank_key(ob) > rank_key(cur):
            buckets[b] = ob
    return [buckets[b] for b in sorted(buckets)]


def crop_band(frame, box: dict, top_frac: float, bottom_frac: int | float, upscale: int):
    x1, y1 = int(box["x1"]), int(box["y1"])
    x2, y2 = int(box["x2"]), int(box["y2"])
    h = y2 - y1
    top = y1 + int(h * top_frac)
    bottom = y1 + int(h * bottom_frac)
    band = frame[max(0, top):bottom, max(0, x1):x2]
    if band.size == 0:
        return None
    if upscale > 1:
        band = cv2.resize(band, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    return band


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--per-side", type=int, default=24)
    ap.add_argument("--scores", default=None, type=Path,
                    help="optional orientation-scores.jsonl from score_orientation_pose.py; "
                         "when given, buckets pick by back_score instead of box height")
    ap.add_argument("--top-frac", type=float, default=0.05)
    ap.add_argument("--bottom-frac", type=float, default=0.60)
    ap.add_argument("--upscale", type=int, default=3)
    args = ap.parse_args()

    scores_by_key: dict[str, dict[int, float]] = {}
    if args.scores:
        for row in _load_jsonl(args.scores):
            scores_by_key.setdefault(row["tracklet_key"], {})[row["frame_idx"]] = row["back_score"]

    crops_dir = args.output / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    pairs = [p for p in _load_jsonl(args.ledger) if p["game"] == args.game]
    wanted: set[int] = set()
    selections: list[tuple[str, dict]] = []
    for pair in pairs:
        for side in ("left", "right"):
            side_key = f"{args.game}::{pair['review_id']}::{side}"
            side_scores = scores_by_key.get(side_key) if args.scores else None
            for ob in pick_readable_frames(pair[side].get("observations", []), args.per_side, scores=side_scores):
                wanted.add(ob["frame_idx"])
                selections.append((side_key, ob))

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {args.video}")
    frames: dict[int, object] = {}
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in wanted:
            frames[fi] = frame
        fi += 1
    cap.release()
    missing = wanted - frames.keys()
    if missing:
        raise RuntimeError(f"frames missing from video: {sorted(missing)[:5]}... ({len(missing)})")

    manifest = []
    counts: dict[str, int] = {}
    for side_key, ob in selections:
        band = crop_band(frames[ob["frame_idx"]], ob, args.top_frac, args.bottom_frac, args.upscale)
        if band is None:
            continue
        counts[side_key] = counts.get(side_key, 0) + 1
        name = f"{side_key.split('::')[1]}-{side_key.split('::')[2]}-{counts[side_key]:02d}-f{ob['frame_idx']:06d}.jpg"
        cv2.imwrite(str(crops_dir / name), band)
        manifest.append({"crop": f"crops/{name}", "tracklet_key": side_key, "frame_idx": ob["frame_idx"]})

    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"game": args.game, "crops": len(manifest), "sides": len(counts)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
