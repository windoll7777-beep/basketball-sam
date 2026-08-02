"""Build CBA temporal pairs from reviewed components and simultaneity.

Same pairs come from disjoint time halves of one reviewed component.  Hard
negative pairs require two same-team components to be observed simultaneously
with spatially separate boxes.  Labels and component membership remain in a
private ledger; the package is development-only and cannot train a model.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from build_boundary_endpoint_audit import clipped_box
from build_component_temporal_kpr_audit import _validate_component_result
from build_temporal_identity_benchmark import (
    _stable_id,
    _validate_public_row,
    write_json,
    write_jsonl,
)
from detect_track_atom_boundaries import resolve_frame, sha256_file

TRAINING_SPLITS = ("train", "tune", "test")
GOLD_REVIEW_TIER = "independent_dual_review"


def box_iou(left: dict, right: dict) -> float:
    intersection_width = max(
        0.0,
        min(float(left["x2"]), float(right["x2"]))
        - max(float(left["x1"]), float(right["x1"])),
    )
    intersection_height = max(
        0.0,
        min(float(left["y2"]), float(right["y2"]))
        - max(float(left["y1"]), float(right["y1"])),
    )
    intersection = intersection_width * intersection_height
    left_area = max(0.0, float(left["x2"]) - float(left["x1"])) * max(
        0.0, float(left["y2"]) - float(left["y1"])
    )
    right_area = max(0.0, float(right["x2"]) - float(right["x1"])) * max(
        0.0, float(right["y2"]) - float(right["y1"])
    )
    return intersection / max(1.0, left_area + right_area - intersection)


def stable_team(rows: list[dict]) -> str | None:
    values = [row.get("source_team") for row in rows]
    if not values or any(value not in {"A", "B"} for value in values):
        return None
    counts = Counter(values)
    return values[0] if len(counts) == 1 else None


def context_rows(
    rows: list[dict], anchor: int, *, max_frame_distance: int, max_samples: int
) -> list[dict]:
    nearby = [
        row for row in rows if abs(int(row["frame_idx"]) - anchor) <= max_frame_distance
    ]
    selected = sorted(
        nearby,
        key=lambda row: (
            abs(int(row["frame_idx"]) - anchor),
            int(row["frame_idx"]),
        ),
    )[:max_samples]
    return sorted(selected, key=lambda row: int(row["frame_idx"]))


def same_halves(
    rows: list[dict], max_samples: int, min_samples: int
) -> tuple[list[dict], list[dict]]:
    ordered = sorted(rows, key=lambda row: int(row["frame_idx"]))
    side_count = min(max_samples, len(ordered) // 2)
    if side_count < min_samples:
        return [], []
    return ordered[:side_count], ordered[-side_count:]


def _sequence(
    game_id: str, case_key: str, side: str, sample_ids: list[str], split: str
) -> dict:
    sequence_id = _stable_id("sequence", game_id, case_key, side, *sample_ids)
    return {
        "frame_count": len(sample_ids),
        "game_id": game_id,
        "sample_ids": sample_ids,
        "sequence_id": sequence_id,
        "split": split,
    }


def numeric_sample_handle(sample_id: str) -> int:
    return int(_stable_id("handle", sample_id).rsplit("-", 1)[1][:8], 16)


def build_benchmark(
    *,
    competition: str,
    game_id: str,
    component_result: Path,
    frames_dir: Path,
    output: Path,
    max_samples: int = 8,
    max_frame_distance: int = 24,
    max_simultaneous_iou: float = 0.10,
    min_samples: int = 4,
    review_tier: str | None = None,
    split: str = "development_audit",
) -> dict:
    if competition != "CBA":
        raise ValueError("competition must be CBA for this project")
    if not game_id:
        raise ValueError("game_id is required")
    gold = review_tier is not None
    if gold:
        if review_tier != GOLD_REVIEW_TIER:
            raise ValueError(f"unsupported review tier: {review_tier}")
        if split not in TRAINING_SPLITS:
            raise ValueError("gold-tier benchmark split must be train/tune/test")
        if not 8 <= min_samples <= max_samples <= 16:
            raise ValueError(
                "gold-tier sequences need 8-16 observations per side: "
                "require 8 <= min_samples <= max_samples <= 16"
            )
    else:
        if split != "development_audit":
            raise ValueError(
                "provisional benchmark split must be development_audit"
            )
        if not 4 <= min_samples <= max_samples:
            raise ValueError("min_samples must be >=4 and <= max_samples")
    if max_samples < 4 or max_frame_distance < 0:
        raise ValueError("max_samples must be >=4 and max_frame_distance non-negative")
    if not 0.0 <= max_simultaneous_iou < 1.0:
        raise ValueError("max_simultaneous_iou must be in [0,1)")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    report, rows = _validate_component_result(
        component_result, require_review_tier=review_tier
    )
    assigned_rows = [
        row for row in rows if isinstance(row.get("identity_component_id"), str)
    ]
    by_component: dict[str, list[dict]] = defaultdict(list)
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for row in assigned_rows:
        component_id = row["identity_component_id"]
        by_component[component_id].append(row)
        by_frame[int(row["frame_idx"])].append(row)
    for component_rows in by_component.values():
        component_rows.sort(key=lambda row: int(row["frame_idx"]))

    component_team = {
        component_id: stable_team(component_rows)
        for component_id, component_rows in by_component.items()
    }
    simultaneous: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for frame_idx, frame_rows in sorted(by_frame.items()):
        for left, right in itertools.combinations(frame_rows, 2):
            left_id = left["identity_component_id"]
            right_id = right["identity_component_id"]
            team = component_team[left_id]
            if left_id == right_id or team is None or team != component_team[right_id]:
                continue
            iou = box_iou(left, right)
            if iou > max_simultaneous_iou:
                continue
            key = tuple(sorted((left_id, right_id)))
            simultaneous[key].append(
                {
                    "frame_idx": frame_idx,
                    "iou": iou,
                    "minimum_detection_score": min(
                        float(left.get("score", 0.0)), float(right.get("score", 0.0))
                    ),
                }
            )

    pair_specs = []
    for component_id, component_rows in sorted(by_component.items()):
        left_rows, right_rows = same_halves(component_rows, max_samples, min_samples)
        if not left_rows:
            continue
        pair_specs.append(
            {
                "case_key": f"same|{component_id}",
                "label": "same_identity",
                "hard_negative": False,
                "reason": "disjoint_time_halves_of_reviewed_component",
                "left_component_id": component_id,
                "right_component_id": component_id,
                "left_rows": left_rows,
                "right_rows": right_rows,
                "anchor_frame": None,
                "simultaneous_frames": 0,
                "simultaneous_iou": None,
                "observed_team": component_team[component_id],
            }
        )
    for (left_id, right_id), candidates in sorted(simultaneous.items()):
        anchor = min(
            candidates,
            key=lambda item: (
                item["iou"],
                -item["minimum_detection_score"],
                item["frame_idx"],
            ),
        )
        left_rows = context_rows(
            by_component[left_id],
            anchor["frame_idx"],
            max_frame_distance=max_frame_distance,
            max_samples=max_samples,
        )
        right_rows = context_rows(
            by_component[right_id],
            anchor["frame_idx"],
            max_frame_distance=max_frame_distance,
            max_samples=max_samples,
        )
        if min(len(left_rows), len(right_rows)) < min_samples:
            continue
        pair_specs.append(
            {
                "case_key": f"simultaneous|{left_id}|{right_id}",
                "label": "different_identity",
                "hard_negative": True,
                "reason": "simultaneous_spatially_separate_same_team_components",
                "left_component_id": left_id,
                "right_component_id": right_id,
                "left_rows": left_rows,
                "right_rows": right_rows,
                "anchor_frame": anchor["frame_idx"],
                "simultaneous_frames": len(candidates),
                "simultaneous_iou": round(anchor["iou"], 6),
                "observed_team": component_team[left_id],
            }
        )

    if not pair_specs or not any(spec["hard_negative"] for spec in pair_specs):
        raise ValueError("no simultaneous same-team hard negatives passed the gates")

    output.mkdir(parents=True)
    output_frames = output / "frames"
    output_frames.mkdir()
    sample_rows: dict[str, dict] = {}
    sequence_rows: dict[str, dict] = {}
    private_pairs = []
    for spec in pair_specs:
        side_sequences = {}
        for side in ("left", "right"):
            dataset_sample_ids = []
            component_id = spec[f"{side}_component_id"]
            for row in spec[f"{side}_rows"]:
                frame_idx = int(row["frame_idx"])
                source_frame = resolve_frame(frames_dir, frame_idx)
                if source_frame is None:
                    raise FileNotFoundError(
                        f"no frame image for {frame_idx} in {frames_dir}"
                    )
                image = cv2.imread(str(source_frame))
                if image is None:
                    raise RuntimeError(f"cannot decode frame image: {source_frame}")
                height, width = image.shape[:2]
                frame_name = f"f{frame_idx:06d}.jpg"
                copied_frame = output_frames / frame_name
                if not copied_frame.exists():
                    shutil.copyfile(source_frame, copied_frame)
                sample_id = _stable_id(
                    "component-sample", game_id, component_id, frame_idx
                )
                dataset_sample_id = f"{game_id}::{sample_id}"
                source_tracklet_id = numeric_sample_handle(dataset_sample_id)
                sample = {
                    "bbox": clipped_box(row, width, height),
                    "detection_score": row.get("score"),
                    "frame_idx": frame_idx,
                    "frame_path": f"frames/{frame_name}",
                    "frame_sha256": sha256_file(copied_frame),
                    "frame_size": [width, height],
                    "game_id": game_id,
                    "sample_id": dataset_sample_id,
                    "source_tracklet_id": source_tracklet_id,
                }
                _validate_public_row(sample, "simultaneous benchmark sample")
                previous = sample_rows.get(dataset_sample_id)
                if previous is not None and previous != sample:
                    raise ValueError("sample ID collision")
                sample_rows[dataset_sample_id] = sample
                dataset_sample_ids.append(dataset_sample_id)
            sequence = _sequence(
                game_id, spec["case_key"], side, dataset_sample_ids, split
            )
            _validate_public_row(sequence, "simultaneous benchmark sequence")
            previous_sequence = sequence_rows.get(sequence["sequence_id"])
            if previous_sequence is not None and previous_sequence != sequence:
                raise ValueError("sequence ID collision")
            sequence_rows[sequence["sequence_id"]] = sequence
            side_sequences[side] = sequence
        pair_id = _stable_id("pair", game_id, spec["case_key"])
        private_pair = {
            "anchor_frame": spec["anchor_frame"],
            "gold_eligible": gold,
            "hard_negative": spec["hard_negative"],
            "hard_negative_reason": spec["reason"]
            if spec["hard_negative"]
            else None,
            "label": spec["label"],
            "left_component_id": spec["left_component_id"],
            "left_sequence_id": side_sequences["left"]["sequence_id"],
            "observed_team": spec["observed_team"],
            "pair_id": pair_id,
            "provisional_single_review": not gold,
            "right_component_id": spec["right_component_id"],
            "right_sequence_id": side_sequences["right"]["sequence_id"],
            "selection_reason": spec["reason"],
            "simultaneous_frames": spec["simultaneous_frames"],
            "simultaneous_iou": spec["simultaneous_iou"],
            "split": split,
            "training_allowed": False,
        }
        if gold:
            private_pair["review_tier"] = review_tier
        private_pairs.append(private_pair)

    public_samples = sorted(sample_rows.values(), key=lambda row: row["sample_id"])
    public_sequences = sorted(
        sequence_rows.values(), key=lambda row: row["sequence_id"]
    )
    private_pairs.sort(key=lambda row: row["pair_id"])
    samples_path = output / "samples.jsonl"
    pose_tracks_path = output / "pose_tracks.jsonl"
    sequences_path = output / "sequences.jsonl"
    pairs_path = output / "private_pairs.jsonl"
    write_jsonl(samples_path, public_samples)
    pose_tracks = [
        {
            "frame_idx": sample["frame_idx"],
            "obj_id": sample["source_tracklet_id"],
            "sample_id": sample["sample_id"],
            "x1": sample["bbox"][0],
            "x2": sample["bbox"][2],
            "y1": sample["bbox"][1],
            "y2": sample["bbox"][3],
        }
        for sample in public_samples
    ]
    if len({(row["frame_idx"], row["obj_id"]) for row in pose_tracks}) != len(
        pose_tracks
    ):
        raise ValueError("anonymous pose-track handle collision")
    write_jsonl(pose_tracks_path, pose_tracks)
    write_jsonl(sequences_path, public_sequences)
    write_jsonl(pairs_path, private_pairs)
    labels = Counter(row["label"] for row in private_pairs)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "competition": competition,
        "evaluation_scope": split,
        "gold_eligible": gold,
        "identity_eligible": False,
        "production_change_allowed": False,
        "provisional_single_review": not gold,
        "training_allowed": False,
        "inputs": {
            "component_manifest": {
                "path": str(component_result / "manifest.json"),
                "sha256": sha256_file(component_result / "manifest.json"),
            },
            "component_report": {
                "path": str(component_result / "identity_components.json"),
                "sha256": sha256_file(component_result / "identity_components.json"),
            },
            "component_tracklets": {
                "path": str(component_result / "component_tracklets.jsonl"),
                "sha256": sha256_file(component_result / "component_tracklets.jsonl"),
            },
            "frames_dir": str(frames_dir),
        },
        "outputs": {
            "samples.jsonl": sha256_file(samples_path),
            "pose_tracks.jsonl": sha256_file(pose_tracks_path),
            "sequences.jsonl": sha256_file(sequences_path),
            "private_pairs.jsonl": sha256_file(pairs_path),
        },
        "parameters": {
            "max_frame_distance": max_frame_distance,
            "max_samples": max_samples,
            "max_simultaneous_iou": max_simultaneous_iou,
            "minimum_samples_per_sequence": min_samples,
        },
        "privacy": {
            "component_membership": "private_pairs only",
            "labels": "private_pairs only",
            "public_gpu_ledgers": [
                "samples.jsonl",
                "pose_tracks.jsonl",
                "sequences.jsonl",
            ],
        },
        "summary": {
            "component_observations": len(assigned_rows),
            "components": len(by_component),
            "hard_negative_pairs": labels["different_identity"],
            "labels": dict(sorted(labels.items())),
            "pairs": len(private_pairs),
            "samples": len(public_samples),
            "same_pairs": labels["same_identity"],
            "sequences": len(public_sequences),
            "source_unknown_observations": report["summary"]["unknown_observations"],
        },
    }
    if gold:
        manifest["review_tier"] = review_tier
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", choices=("CBA",), required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--component-result", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-frame-distance", type=int, default=24)
    parser.add_argument("--max-simultaneous-iou", type=float, default=0.10)
    parser.add_argument("--min-samples", type=int, default=4)
    parser.add_argument("--review-tier", choices=("independent_dual_review",))
    parser.add_argument(
        "--split",
        choices=("development_audit", "train", "tune", "test"),
        default="development_audit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_benchmark(
            competition=args.competition,
            game_id=args.game_id,
            component_result=args.component_result,
            frames_dir=args.frames_dir,
            output=args.output,
            max_samples=args.max_samples,
            max_frame_distance=args.max_frame_distance,
            max_simultaneous_iou=args.max_simultaneous_iou,
            min_samples=args.min_samples,
            review_tier=args.review_tier,
            split=args.split,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
