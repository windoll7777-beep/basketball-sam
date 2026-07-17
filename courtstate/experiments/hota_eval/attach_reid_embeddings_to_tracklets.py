"""Attach quality-gated per-frame ReID embeddings to immutable tracklet rows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_key(row: dict) -> tuple[int, int, int]:
    return (
        int(row["frame_idx"]),
        int(row.get("shot_id", 0)),
        int(row.get("tracklet_id", row.get("source_tracklet_id", row.get("obj_id")))),
    )


def attach(tracklets: list[dict], embeddings: list[dict]) -> tuple[list[dict], dict]:
    embedding_by_key = {}
    for row in embeddings:
        key = row_key(row)
        if key in embedding_by_key:
            raise ValueError(f"duplicate embedding mapping: {key}")
        embedding_by_key[key] = row

    output = []
    matched = set()
    for row in tracklets:
        key = row_key(row)
        embedding_row = embedding_by_key.get(key)
        if embedding_row is None:
            output.append(dict(row))
            continue
        if str(embedding_row["tracklet_key"]) != f"{key[1]}:{key[2]}":
            raise ValueError(f"tracklet key mismatch for embedding: {key}")
        matched.add(key)
        output.append(row | {"embedding": embedding_row["embedding"], "embedding_sample_id": embedding_row["sample_id"]})
    missing = sorted(set(embedding_by_key) - matched)
    if missing:
        raise ValueError(f"embeddings did not map to tracklets: {missing[:5]}")
    return output, {
        "tracklet_rows": len(tracklets),
        "embedded_rows": len(matched),
        "unembedded_rows": len(tracklets) - len(matched),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    rows, stats = attach(read_jsonl(args.tracklets), read_jsonl(args.embeddings))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(stats, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
