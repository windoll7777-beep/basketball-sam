"""Evaluate CBA temporal component pairs with label-separated GPU features.

The benchmark is a provisional single-review development audit.  This module
verifies the complete local/remote checksum chain before opening the private
pair ledger, then reports quality-weighted temporal KPR distances.  It never
produces a training label or a production threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_boundary_endpoint_kpr import (
    aggregate_side,
    distribution,
    index_unique,
    rank_auc,
    read_jsonl,
    side_similarity,
)

PRIVATE_KEYS = {
    "gold_eligible",
    "hard_negative",
    "identity_component_id",
    "label",
    "left_component_id",
    "pair_id",
    "review_tier",
    "right_component_id",
    "training_allowed",
}

TRAINING_SPLITS = ("train", "tune", "test")
GOLD_REVIEW_TIER = "independent_dual_review"


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _bound(path: Path, expected: object, description: str) -> None:
    if not path.is_file() or not isinstance(expected, str):
        raise ValueError(f"{description} binding missing")
    if sha256_file(path) != expected:
        raise ValueError(f"{description} checksum mismatch")


def _safe_manifest(manifest: dict, description: str, *, cpu: bool = False) -> None:
    if (
        manifest.get("advisory_only") is not True
        or manifest.get("training_allowed") is not False
    ):
        raise ValueError(f"{description} safety flags are invalid")
    if cpu and manifest.get("cpu_fallback_allowed") is not False:
        raise ValueError(f"{description} permits CPU fallback")


def _validate_benchmark(
    benchmark: Path,
) -> tuple[dict, list[dict], list[dict], list[dict], Path, str | None]:
    manifest_path = benchmark / "manifest.json"
    samples_path = benchmark / "samples.jsonl"
    tracks_path = benchmark / "pose_tracks.jsonl"
    sequences_path = benchmark / "sequences.jsonl"
    pairs_path = benchmark / "private_pairs.jsonl"
    manifest = read_json(manifest_path)
    _safe_manifest(manifest, "benchmark")
    review_tier = manifest.get("review_tier")
    if review_tier is None:
        if (
            manifest.get("competition") != "CBA"
            or manifest.get("gold_eligible") is not False
            or manifest.get("identity_eligible") is not False
            or manifest.get("production_change_allowed") is not False
            or manifest.get("provisional_single_review") is not True
        ):
            raise ValueError("benchmark is not a safe CBA development audit")
    elif review_tier == GOLD_REVIEW_TIER:
        if (
            manifest.get("competition") != "CBA"
            or manifest.get("gold_eligible") is not True
            or manifest.get("identity_eligible") is not False
            or manifest.get("production_change_allowed") is not False
            or manifest.get("provisional_single_review") is not False
        ):
            raise ValueError("benchmark is not a safe CBA gold audit")
    else:
        raise ValueError(f"unknown benchmark review tier: {review_tier}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("benchmark output bindings are missing")
    for name, path in (
        ("samples.jsonl", samples_path),
        ("pose_tracks.jsonl", tracks_path),
        ("sequences.jsonl", sequences_path),
        ("private_pairs.jsonl", pairs_path),
    ):
        _bound(path, outputs.get(name), f"benchmark {name}")

    samples = read_jsonl(samples_path)
    sequences = read_jsonl(sequences_path)
    pairs = read_jsonl(pairs_path)
    summary = manifest.get("summary")
    if not isinstance(summary, dict) or (
        summary.get("samples") != len(samples)
        or summary.get("sequences") != len(sequences)
        or summary.get("pairs") != len(pairs)
    ):
        raise ValueError("benchmark summary mismatch")
    for row in samples + sequences:
        leaked = PRIVATE_KEYS & set(row)
        if leaked:
            raise ValueError(f"public benchmark row leaks private fields: {sorted(leaked)}")
    return manifest, samples, sequences, pairs, tracks_path, review_tier


def _validate_materialization(
    original_samples: list[dict],
    original_samples_path: Path,
    materialized_samples_path: Path,
    materialization_manifest_path: Path,
) -> tuple[list[dict], dict]:
    manifest = read_json(materialization_manifest_path)
    _safe_manifest(manifest, "materialization")
    if manifest.get("labels_used") is not False:
        raise ValueError("materialization opened labels")
    inputs = manifest.get("inputs")
    output = manifest.get("output")
    if not isinstance(inputs, dict) or not isinstance(output, dict):
        raise ValueError("materialization bindings are missing")
    sample_input = inputs.get("samples")
    sample_output = output.get("samples")
    if not isinstance(sample_input, dict) or not isinstance(sample_output, dict):
        raise ValueError("materialization sample bindings are missing")
    _bound(original_samples_path, sample_input.get("sha256"), "source samples")
    _bound(
        materialized_samples_path,
        sample_output.get("sha256"),
        "materialized samples",
    )

    rebound = read_jsonl(materialized_samples_path)
    source_by_id = index_unique(original_samples, "sample_id", "source sample")
    rebound_by_id = index_unique(rebound, "sample_id", "materialized sample")
    if set(source_by_id) != set(rebound_by_id):
        raise ValueError("materialized sample ID coverage mismatch")
    stable_fields = (
        "bbox",
        "detection_score",
        "frame_idx",
        "frame_size",
        "game_id",
        "source_tracklet_id",
    )
    for sample_id, source in source_by_id.items():
        row = rebound_by_id[sample_id]
        leaked = PRIVATE_KEYS & set(row)
        if leaked:
            raise ValueError(f"materialized sample leaks private fields: {sample_id}")
        if any(row.get(field) != source.get(field) for field in stable_fields):
            raise ValueError(f"materialized sample changed observation: {sample_id}")
    summary = manifest.get("summary")
    if not isinstance(summary, dict) or summary.get("samples") != len(rebound):
        raise ValueError("materialization summary mismatch")
    return rebound, manifest


def _validate_gpu_chain(
    *,
    rebound_samples_path: Path,
    tracks_path: Path,
    pose_manifest_path: Path,
    poses_path: Path,
    kpr_manifest_path: Path,
    embeddings_path: Path,
    sample_count: int,
) -> tuple[list[dict], list[dict], dict, dict]:
    pose_manifest = read_json(pose_manifest_path)
    kpr_manifest = read_json(kpr_manifest_path)
    _safe_manifest(pose_manifest, "pose", cpu=True)
    _safe_manifest(kpr_manifest, "KPR", cpu=True)
    pose_inputs = pose_manifest.get("inputs")
    kpr_inputs = kpr_manifest.get("inputs")
    if not isinstance(pose_inputs, dict) or not isinstance(kpr_inputs, dict):
        raise ValueError("GPU input bindings are missing")
    _bound(
        rebound_samples_path,
        pose_inputs.get("samples", {}).get("sha256"),
        "pose samples",
    )
    _bound(
        tracks_path,
        pose_inputs.get("tracks", {}).get("sha256"),
        "pose tracks",
    )
    _bound(poses_path, pose_manifest.get("output", {}).get("sha256"), "pose output")
    _bound(
        rebound_samples_path,
        kpr_inputs.get("samples", {}).get("sha256"),
        "KPR samples",
    )
    _bound(poses_path, kpr_inputs.get("pose", {}).get("sha256"), "KPR poses")
    _bound(
        embeddings_path,
        kpr_manifest.get("output", {}).get("sha256"),
        "KPR embeddings",
    )
    poses = read_jsonl(poses_path)
    embeddings = read_jsonl(embeddings_path)
    for manifest, rows, description in (
        (pose_manifest, poses, "pose"),
        (kpr_manifest, embeddings, "KPR"),
    ):
        summary = manifest.get("summary")
        if (
            not isinstance(summary, dict)
            or summary.get("samples") != sample_count
            or summary.get("written") != len(rows)
            or len(rows) != sample_count
        ):
            raise ValueError(f"{description} coverage mismatch")
    return poses, embeddings, pose_manifest, kpr_manifest


def _validate_sequences(
    samples: list[dict],
    sequences: list[dict],
    pairs: list[dict],
    review_tier: str | None = None,
) -> tuple[dict[str, dict], dict[str, dict]]:
    gold = review_tier is not None
    min_frames, max_frames = (8, 16) if gold else (4, 8)
    sample_by_id = index_unique(samples, "sample_id", "sample")
    sequence_by_id = index_unique(sequences, "sequence_id", "sequence")
    for sequence in sequences:
        sample_ids = sequence.get("sample_ids")
        split = sequence.get("split")
        valid_split = split in TRAINING_SPLITS if gold else split == "development_audit"
        if (
            not valid_split
            or not isinstance(sample_ids, list)
            or not min_frames <= len(sample_ids) <= max_frames
            or sequence.get("frame_count") != len(sample_ids)
            or len(set(sample_ids)) != len(sample_ids)
            or any(sample_id not in sample_by_id for sample_id in sample_ids)
        ):
            raise ValueError(f"invalid temporal sequence: {sequence.get('sequence_id')}")
        frames = [sample_by_id[sample_id]["frame_idx"] for sample_id in sample_ids]
        if frames != sorted(frames):
            raise ValueError(f"sequence is not chronological: {sequence['sequence_id']}")

    seen_pairs = set()
    for pair in pairs:
        pair_id = pair.get("pair_id")
        label = pair.get("label")
        if not isinstance(pair_id, str) or pair_id in seen_pairs:
            raise ValueError("duplicate or invalid private pair")
        seen_pairs.add(pair_id)
        left_sequence = sequence_by_id.get(pair.get("left_sequence_id"))
        right_sequence = sequence_by_id.get(pair.get("right_sequence_id"))
        if gold:
            safe_flags = (
                pair.get("split") in TRAINING_SPLITS
                and pair.get("gold_eligible") is True
                and pair.get("training_allowed") is False
                and pair.get("provisional_single_review") is False
                and pair.get("review_tier") == review_tier
            )
        else:
            safe_flags = (
                pair.get("split") == "development_audit"
                and pair.get("gold_eligible") is False
                and pair.get("training_allowed") is False
                and pair.get("provisional_single_review") is True
            )
        if (
            label not in {"same_identity", "different_identity"}
            or not safe_flags
            or left_sequence is None
            or right_sequence is None
            or left_sequence["split"] != pair.get("split")
            or right_sequence["split"] != pair.get("split")
        ):
            raise ValueError(f"unsafe private pair: {pair_id}")
        same_component = pair.get("left_component_id") == pair.get(
            "right_component_id"
        )
        if label == "same_identity" and (
            not same_component or pair.get("hard_negative") is not False
        ):
            raise ValueError(f"invalid same pair: {pair_id}")
        if label == "different_identity" and (
            same_component
            or pair.get("hard_negative") is not True
            or not isinstance(pair.get("anchor_frame"), int)
            or not isinstance(pair.get("simultaneous_frames"), int)
            or pair["simultaneous_frames"] < 1
        ):
            raise ValueError(f"invalid simultaneous hard negative: {pair_id}")
    return sample_by_id, sequence_by_id


def evaluate(
    samples: list[dict],
    sequences: list[dict],
    pairs: list[dict],
    embedding_rows: list[dict],
    review_tier: str | None = None,
) -> dict:
    gold = review_tier is not None
    sample_by_id, sequence_by_id = _validate_sequences(
        samples, sequences, pairs, review_tier
    )
    embedding_by_id = index_unique(embedding_rows, "sample_id", "embedding")
    if set(sample_by_id) != set(embedding_by_id):
        raise ValueError("embedding sample coverage mismatch")
    for sample_id, embedding in embedding_by_id.items():
        leaked = PRIVATE_KEYS & set(embedding)
        if leaked:
            raise ValueError(f"embedding leaks private fields: {sample_id}")
        sample = sample_by_id[sample_id]
        if (
            embedding.get("frame_idx") != sample.get("frame_idx")
            or embedding.get("source_tracklet_id") != sample.get("source_tracklet_id")
        ):
            raise ValueError(f"embedding observation binding mismatch: {sample_id}")

    scored = []
    unavailable = 0
    prompt_values = []
    for pair in sorted(pairs, key=lambda row: row["pair_id"]):
        left_ids = sequence_by_id[pair["left_sequence_id"]]["sample_ids"]
        right_ids = sequence_by_id[pair["right_sequence_id"]]["sample_ids"]
        left = aggregate_side(left_ids, embedding_by_id)
        right = aggregate_side(right_ids, embedding_by_id)
        similarity = side_similarity(left, right)
        if similarity is None:
            unavailable += 1
        left_prompt = round(left["prompt_coverage"], 6) if left else None
        right_prompt = round(right["prompt_coverage"], 6) if right else None
        prompt_values.extend(
            value for value in (left_prompt, right_prompt) if value is not None
        )
        scored.append(
            {
                "anchor_frame": pair.get("anchor_frame"),
                "hard_negative": pair["hard_negative"],
                "label": pair["label"],
                "left_prompt_coverage": left_prompt,
                "left_samples": len(left_ids),
                "pair_id": pair["pair_id"],
                "right_prompt_coverage": right_prompt,
                "right_samples": len(right_ids),
                "simultaneous_frames": pair.get("simultaneous_frames"),
                "temporal_pool_distance": (
                    round(1.0 - similarity, 6) if similarity is not None else None
                ),
            }
        )

    different = [
        row["temporal_pool_distance"]
        for row in scored
        if row["label"] == "different_identity"
        and row["temporal_pool_distance"] is not None
    ]
    same = [
        row["temporal_pool_distance"]
        for row in scored
        if row["label"] == "same_identity"
        and row["temporal_pool_distance"] is not None
    ]
    complete = bool(different and same and min(different) > max(same))
    confusing_different = sum(value <= max(same) for value in different) if same else 0
    confusing_same = sum(value >= min(different) for value in same) if different else 0
    all_prompts = bool(prompt_values) and all(value == 1.0 for value in prompt_values)
    if gold:
        status = (
            "gold_complete_separation_no_threshold_without_readiness_gate"
            if complete and unavailable == 0 and all_prompts
            else "gold_kpr_temporal_signal_insufficient"
        )
        decision = (
            "generic KPR separates these Gold pairs; still no production threshold — "
            "the v3 seed must pass the readiness Gate before any training"
            if status.startswith("gold_complete")
            else "keep generic KPR as weak evidence; these Gold pairs feed the v3 "
            "seed for a basketball temporal encoder"
        )
    else:
        status = (
            "provisional_complete_separation_requires_double_review_and_heldout"
            if complete and unavailable == 0 and all_prompts
            else "generic_kpr_temporal_signal_insufficient"
        )
        decision = (
            "freeze this audit only; obtain independent CBA review and held-out games before training"
            if status.startswith("provisional_complete")
            else "keep generic KPR as weak evidence and collect CBA Gold for a basketball temporal encoder"
        )
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "contains_private_labels": True,
        "gold_eligible": gold,
        "production_change_allowed": False,
        "provisional_single_review": not gold,
        "training_allowed": False,
        "metric_scope": "CBA3 provisional component sequences and simultaneous same-team hard negatives",
        "summary": {
            "pairs": len(scored),
            "same_pairs": len(same),
            "hard_negative_pairs": len(different),
            "feature_unavailable_pairs": unavailable,
            "all_prompts_available": all_prompts,
            "same_distance": distribution(same),
            "hard_negative_distance": distribution(different),
            "hard_negative_rank_auc": rank_auc(different, same),
            "complete_same_different_separation": complete,
            "hard_negatives_at_or_below_same_max": confusing_different,
            "same_pairs_at_or_above_hard_negative_min": confusing_same,
            "proposed_threshold": None,
            "status": status,
            "decision": decision,
        },
        "pairs": scored,
    }
    if gold:
        report["competition"] = "CBA"
        report["metric_scope"] = (
            "CBA independent dual-review Gold component sequences and "
            "simultaneous same-team hard negatives"
        )
        report["review_tier"] = review_tier
    return report


def build_report(
    *,
    benchmark: Path,
    materialized_samples: Path,
    materialization_manifest: Path,
    poses: Path,
    pose_manifest: Path,
    embeddings: Path,
    kpr_manifest: Path,
    output: Path,
) -> dict:
    manifest, source_samples, sequences, pairs, tracks_path, review_tier = (
        _validate_benchmark(benchmark)
    )
    source_samples_path = benchmark / "samples.jsonl"
    rebound, materialization = _validate_materialization(
        source_samples,
        source_samples_path,
        materialized_samples,
        materialization_manifest,
    )
    pose_rows, embedding_rows, pose_run, kpr_run = _validate_gpu_chain(
        rebound_samples_path=materialized_samples,
        tracks_path=tracks_path,
        pose_manifest_path=pose_manifest,
        poses_path=poses,
        kpr_manifest_path=kpr_manifest,
        embeddings_path=embeddings,
        sample_count=len(rebound),
    )
    rebound_by_id = index_unique(rebound, "sample_id", "materialized sample")
    pose_by_id = index_unique(pose_rows, "sample_id", "pose")
    if set(rebound_by_id) != set(pose_by_id):
        raise ValueError("pose sample coverage mismatch")
    for sample_id, pose in pose_by_id.items():
        sample = rebound_by_id[sample_id]
        if (
            pose.get("frame_idx") != sample.get("frame_idx")
            or pose.get("obj_id") != sample.get("source_tracklet_id")
        ):
            raise ValueError(f"pose observation binding mismatch: {sample_id}")

    report = evaluate(rebound, sequences, pairs, embedding_rows, review_tier)
    report["inputs"] = {
        "benchmark_manifest": {
            "path": str(benchmark / "manifest.json"),
            "sha256": sha256_file(benchmark / "manifest.json"),
        },
        "samples": {
            "path": str(source_samples_path),
            "sha256": sha256_file(source_samples_path),
        },
        "sequences": {
            "path": str(benchmark / "sequences.jsonl"),
            "sha256": sha256_file(benchmark / "sequences.jsonl"),
        },
        "private_pairs": {
            "path": str(benchmark / "private_pairs.jsonl"),
            "sha256": sha256_file(benchmark / "private_pairs.jsonl"),
        },
        "materialized_samples": {
            "path": str(materialized_samples),
            "sha256": sha256_file(materialized_samples),
        },
        "materialization_manifest": {
            "path": str(materialization_manifest),
            "sha256": sha256_file(materialization_manifest),
        },
        "poses": {"path": str(poses), "sha256": sha256_file(poses)},
        "pose_manifest": {
            "path": str(pose_manifest),
            "sha256": sha256_file(pose_manifest),
        },
        "embeddings": {
            "path": str(embeddings),
            "sha256": sha256_file(embeddings),
        },
        "kpr_manifest": {
            "path": str(kpr_manifest),
            "sha256": sha256_file(kpr_manifest),
        },
    }
    report["provenance"] = {
        "benchmark_outputs": manifest["outputs"],
        "materialization_video_sha256": materialization["inputs"]["video"][
            "sha256"
        ],
        "pose_model_sha256": pose_run["inputs"]["model"]["sha256"],
        "kpr_checkpoint_sha256": kpr_run["inputs"]["checkpoint"]["sha256"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--materialized-samples", required=True, type=Path)
    parser.add_argument("--materialization-manifest", required=True, type=Path)
    parser.add_argument("--poses", required=True, type=Path)
    parser.add_argument("--pose-manifest", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--kpr-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        benchmark=args.benchmark,
        materialized_samples=args.materialized_samples,
        materialization_manifest=args.materialization_manifest,
        poses=args.poses,
        pose_manifest=args.pose_manifest,
        embeddings=args.embeddings,
        kpr_manifest=args.kpr_manifest,
        output=args.output,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
