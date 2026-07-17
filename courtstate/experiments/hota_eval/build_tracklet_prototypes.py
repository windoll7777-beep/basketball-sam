"""Build deterministic multi-frame KPR tracklet prototypes."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-frame-gap", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_rows(rows: list[dict], top_k: int, min_frame_gap: int) -> list[dict]:
    selected = []
    for row in sorted(rows, key=lambda item: (-item["quality_score"], item["frame_idx"], item["sample_id"])):
        if all(abs(row["frame_idx"] - existing["frame_idx"]) >= min_frame_gap for existing in selected):
            selected.append(row)
            if len(selected) == top_k:
                break
    return sorted(selected, key=lambda item: item["frame_idx"])


def normalized_flat(embedding: np.ndarray, visibility: np.ndarray) -> np.ndarray:
    weighted = embedding * visibility[:, None]
    vector = weighted.reshape(-1)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def aggregate(rows: list[dict]) -> dict:
    embeddings = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
    visibility = np.asarray([row["visibility_scores"] for row in rows], dtype=np.float32)
    quality = np.asarray([row["quality_score"] for row in rows], dtype=np.float32)
    mean_embedding = embeddings.mean(axis=0)
    mean_visibility = visibility.mean(axis=0)
    frame_weights = quality * np.maximum(visibility.mean(axis=1), 1e-6)
    frame_weights = frame_weights / frame_weights.sum()
    weighted_embedding = np.sum(embeddings * frame_weights[:, None, None], axis=0)
    weighted_visibility = np.sum(visibility * frame_weights[:, None], axis=0)
    vectors = np.asarray([normalized_flat(embedding, visible) for embedding, visible in zip(embeddings, visibility)])
    similarity = vectors @ vectors.T
    medoid_index = int(np.argmax(similarity.mean(axis=1)))
    return {
        "mean_embedding": mean_embedding.round(5).tolist(),
        "mean_visibility": mean_visibility.round(5).tolist(),
        "weighted_embedding": weighted_embedding.round(5).tolist(),
        "weighted_visibility": weighted_visibility.round(5).tolist(),
        "medoid_sample_id": rows[medoid_index]["sample_id"],
        "medoid_embedding": embeddings[medoid_index].round(5).tolist(),
        "medoid_visibility": visibility[medoid_index].round(5).tolist(),
    }


def self_test() -> int:
    rows = [
        {"sample_id": "a", "frame_idx": 0, "quality_score": 0.9},
        {"sample_id": "b", "frame_idx": 1, "quality_score": 1.0},
        {"sample_id": "c", "frame_idx": 5, "quality_score": 0.8},
    ]
    assert [row["sample_id"] for row in select_rows(rows, 2, 3)] == ["b", "c"]
    print("ok", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test()
    if args.embeddings is None or args.quality is None or args.output is None:
        raise ValueError("--embeddings, --quality, and --output required")
    embeddings = read_jsonl(args.embeddings)
    quality = {row["sample_id"]: row for row in read_jsonl(args.quality)}
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in embeddings:
        quality_row = quality.get(row["sample_id"])
        if quality_row is None or not quality_row.get("appearance_update_allowed"):
            continue
        by_group[row["positive_group_key"]].append(row | {"quality_score": float(quality_row["quality_score"])})
    prototypes = []
    for group, rows in sorted(by_group.items()):
        selected = select_rows(rows, args.top_k, args.min_frame_gap)
        aggregated = aggregate(selected)
        first = selected[0]
        prototypes.append(
            {
                "tracklet_key": group.replace("shot", "").replace("tracklet", "").replace(":", ":"),
                "positive_group_key": group,
                "shot_id": first["shot_id"],
                "tracklet_id": first["source_tracklet_id"],
                "selected_sample_ids": [row["sample_id"] for row in selected],
                "selected_frames": [row["frame_idx"] for row in selected],
                "selected_count": len(selected),
                **aggregated,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as target:
        for row in prototypes:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"tracklets": len(prototypes), "selected_frames": sum(row["selected_count"] for row in prototypes)}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
