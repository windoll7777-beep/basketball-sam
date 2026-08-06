"""Materialize pose-extraction samples for temporal identity pairs.

For each side of every ledger pair, pick up to ``--max-per-side`` observations
closest to the review anchor (reviewers attested identity *at the boundary*),
restricted to frames that exist in the given frames dir.  Emits samples.jsonl +
tracks.jsonl in the format expected by extract_boundary_endpoint_pose.py.

Runs wherever the frames live (bb198 freeze materialization dirs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pick_anchor_frames(observations: list[dict], anchor: int, frames_dir: Path, max_per_side: int) -> tuple[list[dict], int]:
    """Up to ``max_per_side`` observations nearest the review anchor that have frames."""
    chosen, missing = [], 0
    for ob in sorted(observations, key=lambda r: abs(r["frame_idx"] - anchor)):
        if (frames_dir / f"f{ob['frame_idx']:06d}.jpg").exists():
            chosen.append(ob)
            if len(chosen) >= max_per_side:
                break
        else:
            missing += 1
    return sorted(chosen, key=lambda r: r["frame_idx"]), missing


def sample_id_for(game: str, tracklet_key: str, frame_idx: int) -> str:
    raw = f"{game}|{tracklet_key}|{frame_idx}"
    return f"{game}::temporal-sample-{hashlib.sha256(raw.encode()).hexdigest()[:20]}"


def materialize_game(
    game: str,
    ledger_rows: list[dict],
    frames_dir: Path,
    max_per_side: int,
    frame_size: tuple[int, int] = (1280, 720),
) -> tuple[list[dict], list[dict], dict]:
    samples: dict[str, dict] = {}
    frame_sha: dict[int, str] = {}
    stats = {"pairs": 0, "samples": 0, "missing_frames": 0, "empty_sides": 0}
    for row in ledger_rows:
        if row["game"] != game:
            continue
        stats["pairs"] += 1
        for side in ("left", "right"):
            anchor = row["left_anchor"] if side == "left" else row["right_anchor"]
            chosen, missing = pick_anchor_frames(row[side]["observations"], anchor, frames_dir, max_per_side)
            stats["missing_frames"] += missing
            if not chosen:
                stats["empty_sides"] += 1
            row[side]["sample_ids"] = []
            for ob in chosen:
                sid = sample_id_for(game, row["tracklet_key"], ob["frame_idx"])
                if sid not in samples:
                    frame_idx = ob["frame_idx"]
                    if frame_idx not in frame_sha:
                        frame_sha[frame_idx] = sha256_file(frames_dir / f"f{frame_idx:06d}.jpg")
                    obj = int(hashlib.sha256(f"{row['tracklet_key']}|{frame_idx}".encode()).hexdigest()[:8], 16)
                    w, h = frame_size
                    x1 = int(min(max(ob["x1"], 0), w - 1))
                    y1 = int(min(max(ob["y1"], 0), h - 1))
                    x2 = int(min(max(ob["x2"], x1 + 1), w))
                    y2 = int(min(max(ob["y2"], y1 + 1), h))
                    samples[sid] = {
                        "sample_id": sid,
                        "frame_idx": frame_idx,
                        "frame_path": f"frames/f{frame_idx:06d}.jpg",
                        "frame_sha256": frame_sha[frame_idx],
                        "bbox": [x1, y1, x2, y2],
                        "source_tracklet_id": obj,
                        "detection_score": float(ob.get("score", 1.0)),
                    }
                row[side]["sample_ids"].append(sid)
    tracks = [
        {"sample_id": s["sample_id"], "frame_idx": s["frame_idx"], "obj_id": s["source_tracklet_id"],
         "x1": s["bbox"][0], "y1": s["bbox"][1], "x2": s["bbox"][2], "y2": s["bbox"][3]}
        for s in samples.values()
    ]
    stats["samples"] = len(samples)
    return list(samples.values()), tracks, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--game", required=True)
    ap.add_argument("--frames-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-per-side", type=int, default=16)
    args = ap.parse_args()

    ledger = _load_jsonl(args.ledger)
    samples, tracks, stats = materialize_game(args.game, ledger, args.frames_dir, args.max_per_side)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # persist ledger copy enriched with sample_ids for downstream pair assembly
    for name, rows in (("samples.jsonl", samples), ("tracks.jsonl", tracks)):
        with (args.out_dir / name).open("w", encoding="utf-8") as fh:
            for row in sorted(rows, key=lambda r: r["sample_id"]):
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (args.out_dir / "ledger-with-samples.jsonl").open("w", encoding="utf-8") as fh:
        for row in ledger:
            if row["game"] == args.game:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"game": args.game, **stats}, sort_keys=True))


if __name__ == "__main__":
    main()
