"""Crop jersey bands for temporal-pair sides (for VLM number reading).

For each side of every ledger pair, take the top-K highest-detection-score
near-anchor samples, crop the chest/back band of the (clipped) box from the
materialized frames, upscale, and write a manifest compatible with
read_jersey_numbers.py (``tracklet_key`` = ``<game>::<review_id>::<side>``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--samples", required=True, type=Path)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--frames-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--per-side", type=int, default=8)
    ap.add_argument("--top-frac", type=float, default=0.05)
    ap.add_argument("--bottom-frac", type=float, default=0.60)
    ap.add_argument("--upscale", type=int, default=3)
    args = ap.parse_args()

    crops_dir = args.output / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for pair in _load_jsonl(args.ledger):
        if pair["game"] != args.game:
            continue
        for side in ("left", "right"):
            side_key = f"{args.game}::{pair['review_id']}::{side}"
            obs = pair[side].get("observations", [])
            if not obs:
                continue
            # spread across the whole segment: time-bucket, best score per bucket;
            # near-anchor frames are the swap transition zone and mislead number reads
            obs = sorted(obs, key=lambda r: r["frame_idx"])
            span = max(1, obs[-1]["frame_idx"] - obs[0]["frame_idx"] + 1)
            buckets: dict[int, dict] = {}
            for ob in obs:
                if not (args.frames_dir / f"f{ob['frame_idx']:06d}.jpg").exists():
                    continue
                b = min(args.per_side - 1, (ob["frame_idx"] - obs[0]["frame_idx"]) * args.per_side // span)
                if b not in buckets or ob.get("score", 0) > buckets[b].get("score", 0):
                    buckets[b] = ob
            for rank, b in enumerate(sorted(buckets), 1):
                ob = buckets[b]
                frame = cv2.imread(str(args.frames_dir / f"f{ob['frame_idx']:06d}.jpg"))
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                x1 = int(min(max(ob["x1"], 0), w - 1)); y1 = int(min(max(ob["y1"], 0), h - 1))
                x2 = int(min(max(ob["x2"], x1 + 1), w)); y2 = int(min(max(ob["y2"], y1 + 1), h))
                band_top = y1 + (y2 - y1) * args.top_frac
                band_bottom = y1 + (y2 - y1) * args.bottom_frac
                crop = frame[int(band_top):int(band_bottom), x1:x2]
                if crop.size == 0:
                    continue
                if args.upscale > 1:
                    crop = cv2.resize(crop, None, fx=args.upscale, fy=args.upscale,
                                      interpolation=cv2.INTER_CUBIC)
                name = f"{pair['review_id']}-{side}-b{rank:02d}-f{ob['frame_idx']:06d}.jpg"
                cv2.imwrite(str(crops_dir / name), crop)
                manifest.append({"crop": f"crops/{name}", "tracklet_key": side_key,
                                 "frame_idx": ob["frame_idx"]})
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"game": args.game, "crops": len(manifest)}, sort_keys=True))


if __name__ == "__main__":
    main()
