"""Convert frozen HOTA clip windows into SAM ReID tracklet JSONL files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


SCHEMA_VERSION = 1
CLIP_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clip",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Frozen clip track window; repeat once per clip.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_clip_spec(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name or not raw_path:
        raise ValueError(f"invalid --clip {value!r}; expected NAME=PATH")
    if not CLIP_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"invalid clip name {name!r}")
    return name, Path(raw_path)


def read_clip(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing clip window: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
        raise ValueError(f"invalid clip window payload: {path}")
    return payload


def convert_clip(name: str, shot_id: int, path: Path) -> tuple[list[dict], dict]:
    payload = read_clip(path)
    frames = payload["frames"]
    if not frames:
        raise ValueError(f"clip {name} has no frames")

    start_frame = int(payload["start_frame"])
    end_frame = int(payload["end_frame"])
    expected_frames = list(range(start_frame, end_frame + 1))
    actual_frames = [int(frame["frame_idx"]) for frame in frames]
    if actual_frames != expected_frames:
        raise ValueError(f"clip {name} frames are not contiguous or do not match metadata")

    rows: list[dict] = []
    seen: set[tuple[int, int]] = set()
    team_counts: Counter[str] = Counter()
    tracklet_ids: set[int] = set()
    for expected_clip_frame, frame in enumerate(frames):
        frame_idx = int(frame["frame_idx"])
        clip_frame = int(frame["clip_frame"])
        if clip_frame != expected_clip_frame:
            raise ValueError(f"clip {name} has unexpected clip_frame={clip_frame}")
        frame_rows = frame.get("rows")
        if not isinstance(frame_rows, list):
            raise ValueError(f"clip {name} frame {frame_idx} rows must be a list")
        for source in frame_rows:
            obj_id = int(source["obj_id"])
            key = (frame_idx, obj_id)
            if key in seen:
                raise ValueError(f"clip {name} has duplicate object {obj_id} in frame {frame_idx}")
            seen.add(key)
            x1, y1, x2, y2 = (float(source[field]) for field in ("x1", "y1", "x2", "y2"))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"clip {name} object {obj_id} has invalid bbox in frame {frame_idx}")
            team = source.get("team")
            if team not in ("A", "B"):
                raise ValueError(f"clip {name} object {obj_id} has invalid team {team!r}")
            team_counts[team] += 1
            tracklet_ids.add(obj_id)
            rows.append(
                {
                    "bbox_source": "frozen_occluboost_window",
                    "clip_frame": clip_frame,
                    "clip_name": name,
                    "cls": "player",
                    "court_region": "unknown",
                    "frame_idx": frame_idx,
                    "obj_id": obj_id,
                    "score": 1.0,
                    "shot_id": shot_id,
                    "source_clip": name,
                    "team": team,
                    "team_id": team,
                    "tracklet_id": obj_id,
                    "x1": x1,
                    "x2": x2,
                    "y1": y1,
                    "y2": y2,
                }
            )

    rows.sort(key=lambda row: (row["frame_idx"], row["tracklet_id"]))
    stats = {
        "clip_name": name,
        "shot_id": shot_id,
        "source": str(path),
        "source_sha256": sha256(path),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "frames": len(frames),
        "detections": len(rows),
        "tracklets": len(tracklet_ids),
        "team_detections": dict(sorted(team_counts.items())),
        "court_region": "unknown",
        "requires_court_region_enrichment": True,
    }
    return rows, stats


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    clip_specs = [parse_clip_spec(value) for value in args.clip]
    names = [name for name, _ in clip_specs]
    if len(names) != len(set(names)):
        raise ValueError("clip names must be unique")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_clips = []
    for shot_id, (name, path) in enumerate(clip_specs, start=1):
        rows, stats = convert_clip(name, shot_id, path)
        output = args.output_dir / f"{name}.tracklets.jsonl"
        write_jsonl(output, rows)
        stats["output"] = str(output)
        stats["output_sha256"] = sha256(output)
        manifest_clips.append(stats)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "contract": {
            "bbox_source": "frozen_occluboost_window",
            "court_region": "unknown",
            "requires_court_region_enrichment": True,
            "sam_allowed_court_regions_after_enrichment": "inside",
            "tracklet_key": "shot_id:tracklet_id",
        },
        "clips": manifest_clips,
        "totals": {
            "clips": len(manifest_clips),
            "frames": sum(clip["frames"] for clip in manifest_clips),
            "detections": sum(clip["detections"] for clip in manifest_clips),
            "tracklets": sum(clip["tracklets"] for clip in manifest_clips),
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["totals"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
