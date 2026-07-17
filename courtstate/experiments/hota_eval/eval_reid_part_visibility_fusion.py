"""Evaluate A0 plus a frozen visibility-weighted part-score input branch."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval_reid_training_baselines import (
    canonical_pair_id,
    fixed_metrics,
    read_jsonl,
    select_validation_threshold,
    sha256,
)


ALPHAS = tuple(index / 20 for index in range(21))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--primary-scores", required=True, type=Path)
    parser.add_argument("--primary-metrics", required=True, type=Path)
    parser.add_argument("--part-scores", required=True, type=Path)
    parser.add_argument("--part-metrics", required=True, type=Path)
    parser.add_argument("--part-model", required=True)
    parser.add_argument("--part-weight", required=True, type=Path)
    parser.add_argument("--part-config-reference", required=True, type=Path)
    parser.add_argument("--part-license-status", required=True, choices=("evaluation-only", "cleared"))
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def load_scores(path: Path, model: str | None = None) -> list[dict]:
    rows = read_jsonl(path)
    if model is not None:
        rows = [row for row in rows if row.get("model") == model]
    pair_ids = [str(row["pair_id"]) for row in rows]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError(f"duplicate pair_id in {path}")
    return rows


def expected_pairs(manifest_dir: Path) -> dict[str, dict]:
    expected = {}
    for row in read_jsonl(manifest_dir / "evaluation_pairs.jsonl"):
        if not (
            row.get("source_role") == "evaluation"
            and row.get("status") == "eligible"
            and row.get("split") in {"validation", "test"}
            and row.get("label") in {"same", "different"}
        ):
            continue
        pair_id = canonical_pair_id(row["left_tracklet_key"], row["right_tracklet_key"])
        if pair_id in expected:
            raise ValueError(f"duplicate expected pair_id: {pair_id}")
        expected[pair_id] = {"pair_id": pair_id, "label": row["label"], "split": row["split"]}
    return expected


def validate_pair_contract(rows: list[dict], expected: dict[str, dict], source: str) -> None:
    actual = {str(row["pair_id"]): row for row in rows if str(row["pair_id"]) in expected}
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        raise ValueError(f"{source} pair coverage mismatch: {len(actual)} != {len(expected)}, missing={missing}")
    for pair_id, contract in expected.items():
        row = actual[pair_id]
        if row.get("label") != contract["label"] or row.get("split") != contract["split"]:
            raise ValueError(f"{source} pair contract mismatch: {pair_id}")


def load_provenance(
    manifest_dir: Path,
    primary_scores_path: Path,
    primary_metrics_path: Path,
    part_scores_path: Path,
    part_metrics_path: Path,
    part_model: str,
) -> tuple[dict, dict]:
    manifest_sha256 = sha256(manifest_dir / "manifest.json")
    evaluation_pairs_sha256 = sha256(manifest_dir / "evaluation_pairs.jsonl")
    primary = json.loads(primary_metrics_path.read_text())
    if primary.get("manifest_sha256") != manifest_sha256:
        raise ValueError("primary metrics manifest checksum mismatch")
    if primary.get("scored_pairs_sha256") != sha256(primary_scores_path):
        raise ValueError("primary score checksum mismatch")
    if not primary.get("model"):
        raise ValueError("primary model provenance is missing")
    checkpoint_path = Path(str(primary.get("checkpoint", "")))
    if not checkpoint_path.is_file() or sha256(checkpoint_path) != primary.get("checkpoint_sha256"):
        raise ValueError("primary checkpoint checksum mismatch")
    part = json.loads(part_metrics_path.read_text())
    if part.get("evaluation_pairs_sha256") != evaluation_pairs_sha256:
        raise ValueError("part metrics evaluation-pair checksum mismatch")
    if part.get("scored_pairs_sha256") != sha256(part_scores_path):
        raise ValueError("part score checksum mismatch")
    matching = [row for row in part.get("models", []) if row.get("name") == part_model]
    if len(matching) != 1:
        raise ValueError(f"part model provenance missing or ambiguous: {part_model}")
    part_source = matching[0].get("source", {})
    prototype_path = Path(str(part_source.get("path", "")))
    if not prototype_path.is_file() or sha256(prototype_path) != part_source.get("sha256"):
        raise ValueError("part prototype checksum mismatch")
    return primary, matching[0]


def fuse_rows(primary_rows: list[dict], part_rows: list[dict], alpha: float) -> list[dict]:
    part_by_pair = {str(row["pair_id"]): row for row in part_rows}
    fused = []
    for primary in primary_rows:
        part = part_by_pair.get(str(primary["pair_id"]))
        if part is None:
            continue
        if primary.get("label") != part.get("label") or primary.get("split") != part.get("split"):
            raise ValueError(f"pair contract mismatch: {primary['pair_id']}")
        fused.append(
            {
                "pair_id": str(primary["pair_id"]),
                "label": str(primary["label"]),
                "split": str(primary["split"]),
                "score": alpha * float(primary["score"]) + (1.0 - alpha) * float(part["score"]),
                "primary_score": float(primary["score"]),
                "part_score": float(part["score"]),
            }
        )
    return sorted(fused, key=lambda row: (row["split"], row["pair_id"]))


def select_alpha(primary_rows: list[dict], part_rows: list[dict]) -> dict:
    candidates = []
    for alpha in ALPHAS:
        validation = [row for row in fuse_rows(primary_rows, part_rows, alpha) if row["split"] == "validation"]
        selected = select_validation_threshold(validation)
        if selected.get("status") == "ok":
            candidates.append({"alpha": alpha, "validation_selection": selected})
    if not candidates:
        raise ValueError("no alpha has validation coverage for both classes")
    return max(
        candidates,
        key=lambda row: (
            float(row["validation_selection"]["f1"]),
            float(row["validation_selection"]["precision"]),
            -int(row["validation_selection"]["false_positive"]),
            float(row["alpha"]),
        ),
    )


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    if not args.part_weight.is_file() or not args.part_config_reference.is_file():
        raise FileNotFoundError("part weight or config reference is missing")
    primary_rows = load_scores(args.primary_scores)
    part_rows = load_scores(args.part_scores, args.part_model)
    expected = expected_pairs(args.manifest_dir)
    validate_pair_contract(primary_rows, expected, "primary")
    validate_pair_contract(part_rows, expected, "part visibility")
    primary_rows = [row for row in primary_rows if str(row["pair_id"]) in expected]
    part_rows = [row for row in part_rows if str(row["pair_id"]) in expected]
    primary_metrics, part_model_provenance = load_provenance(
        args.manifest_dir,
        args.primary_scores,
        args.primary_metrics,
        args.part_scores,
        args.part_metrics,
        args.part_model,
    )
    selected = select_alpha(primary_rows, part_rows)
    alpha = float(selected["alpha"])
    fused = fuse_rows(primary_rows, part_rows, alpha)
    if len(fused) != len(primary_rows):
        raise RuntimeError(f"part visibility coverage mismatch: {len(fused)} != {len(primary_rows)}")
    validation = [row for row in fused if row["split"] == "validation"]
    test = [row for row in fused if row["split"] == "test"]
    threshold = float(selected["validation_selection"]["threshold"])
    output = {
        "schema_version": 1,
        "promotion_eligible": False,
        "promotion_blocker": "KPR prototype lacks frozen upstream pose and generation checksums",
        "protocol": {
            "alpha_candidates": list(ALPHAS),
            "selection_split": "validation",
            "primary_weight": alpha,
            "part_weight": 1.0 - alpha,
        },
        "sources": {
            "manifest": {
                "path": str(args.manifest_dir),
                "manifest_sha256": sha256(args.manifest_dir / "manifest.json"),
                "evaluation_pairs_sha256": sha256(args.manifest_dir / "evaluation_pairs.jsonl"),
            },
            "primary": {
                "scores_path": str(args.primary_scores),
                "scores_sha256": sha256(args.primary_scores),
                "metrics_path": str(args.primary_metrics),
                "metrics_sha256": sha256(args.primary_metrics),
                "checkpoint": primary_metrics.get("checkpoint"),
                "checkpoint_sha256": primary_metrics.get("checkpoint_sha256"),
                "checkpoint_epoch": primary_metrics.get("checkpoint_epoch"),
                "model": primary_metrics.get("model"),
            },
            "part_visibility": {
                "scores_path": str(args.part_scores),
                "scores_sha256": sha256(args.part_scores),
                "metrics_path": str(args.part_metrics),
                "metrics_sha256": sha256(args.part_metrics),
                "model": args.part_model,
                "model_provenance": part_model_provenance,
                "weight_reference": {
                    "path": str(args.part_weight),
                    "sha256": sha256(args.part_weight),
                },
                "config_reference": {
                    "path": str(args.part_config_reference),
                    "sha256": sha256(args.part_config_reference),
                },
                "license_status": args.part_license_status,
                "visibility_protocol": "KPR medoid part cosine weighted by paired visibility products",
                "provenance_status": "incomplete_upstream_pose_and_generation_checksums",
            },
        },
        "coverage": {"validation": len(validation), "test": len(test)},
        "validation_selection": selected["validation_selection"],
        "fixed_threshold_test": fixed_metrics(test, threshold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
