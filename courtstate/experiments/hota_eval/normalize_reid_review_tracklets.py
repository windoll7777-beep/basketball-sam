"""Normalize R9 tracklets into explicit, checksum-audited review coordinates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(
    input_path: Path,
    output_path: Path,
    provenance_path: Path,
    game_id: str,
    source_frame_field: str,
    video_frame_field: str,
) -> dict[str, Any]:
    if output_path.exists() or provenance_path.exists():
        raise FileExistsError("normalization outputs must not already exist")
    if not game_id:
        raise ValueError("game_id must be non-empty")
    rows = []
    for line_number, line in enumerate(input_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for field in ("shot_id", "tracklet_id", source_frame_field, video_frame_field, "x1", "y1", "x2", "y2"):
            if field not in row:
                raise ValueError(f"{input_path}:{line_number}: missing {field}")
        source_frame = int(row[source_frame_field])
        video_frame = int(row[video_frame_field])
        expected = {"game_id": game_id, "source_frame_idx": source_frame, "video_frame_idx": video_frame}
        for field, value in expected.items():
            if field in row and row[field] != value:
                raise ValueError(f"{input_path}:{line_number}: conflicting {field}")
        rows.append({**row, **expected})
    if not rows:
        raise ValueError("input contains no tracklets")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    record = {
        "schema_version": 1,
        "game_id": game_id,
        "input": {"path": str(input_path.resolve()), "sha256": sha256(input_path)},
        "output": {"path": str(output_path.resolve()), "sha256": sha256(output_path)},
        "mapping": {"source_frame_idx": source_frame_field, "video_frame_idx": video_frame_field},
        "row_count": len(rows),
    }
    provenance_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--source-frame-field", default="frame_idx")
    parser.add_argument("--video-frame-field", default="frame_idx")
    args = parser.parse_args()
    print(json.dumps(normalize(args.input, args.output, args.provenance, args.game_id, args.source_frame_field, args.video_frame_field), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
