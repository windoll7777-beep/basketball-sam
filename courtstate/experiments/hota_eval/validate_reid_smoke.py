"""Validate conservative A/B association smoke outputs without identity GT.

This validator checks execution contracts only. It deliberately does not report
tracking accuracy before the corresponding human GT has been frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


FEATURE_PAYLOAD_FIELDS = {
    "appearance_emb",
    "embedding",
    "embedding_checkpoint",
    "embedding_model",
    "embedding_sample_id",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edge_key(row: dict) -> tuple[str, str]:
    return str(row["left_tracklet_key"]), str(row["right_tracklet_key"])


def semantic_track(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in FEATURE_PAYLOAD_FIELDS}


def validate(
    baseline_edges: list[dict],
    appearance_edges: list[dict],
    baseline_tracks: list[dict],
    appearance_tracks: list[dict],
    summaries: list[dict],
    require_appearance: bool = False,
    team_min_length: int = 5,
    team_confidence_min: float = 0.8,
) -> dict:
    baseline_by_key = {edge_key(row): row for row in baseline_edges}
    appearance_by_key = {edge_key(row): row for row in appearance_edges}
    duplicate_free = (
        len(baseline_by_key) == len(baseline_edges)
        and len(appearance_by_key) == len(appearance_edges)
    )
    same_edge_keys = baseline_by_key.keys() == appearance_by_key.keys()

    common_keys = sorted(baseline_by_key.keys() & appearance_by_key.keys())
    hard_gate_parity = all(
        baseline_by_key[key].get("allowed") == appearance_by_key[key].get("allowed")
        and baseline_by_key[key].get("hard_rejection") == appearance_by_key[key].get("hard_rejection")
        for key in common_keys
    )
    allowed_appearance = [
        row for row in appearance_edges if row.get("allowed") and row.get("appearance_available")
    ]
    allowed_missing = [
        row for row in appearance_edges if row.get("allowed") and not row.get("appearance_available")
    ]
    missing_fallback_exact = same_edge_keys and all(
        baseline_by_key[edge_key(row)].get("total_cost") == row.get("total_cost")
        for row in allowed_missing
    )
    summary_by_key = {str(row["tracklet_key"]): row for row in summaries}
    duplicate_free_summaries = len(summary_by_key) == len(summaries)
    summary_keys_cover_edges = all(
        left in summary_by_key and right in summary_by_key for left, right in appearance_by_key
    )

    def reliable_team(row: dict) -> str | None:
        team = row.get("team_id")
        if (
            team in {"A", "B"}
            and int(row.get("length", 0)) >= team_min_length
            and float(row.get("team_confidence", 0.0)) >= team_confidence_min
        ):
            return str(team)
        return None

    expected_cross_team = set()
    if summary_keys_cover_edges:
        for key in appearance_by_key:
            left_team = reliable_team(summary_by_key[key[0]])
            right_team = reliable_team(summary_by_key[key[1]])
            if left_team is not None and right_team is not None and left_team != right_team:
                expected_cross_team.add(key)
    cross_team_gate_rejections = sum(
        appearance_by_key[key].get("hard_rejection") == "cross_team" for key in expected_cross_team
    )
    cross_team_allowed = sum(bool(appearance_by_key[key].get("allowed")) for key in expected_cross_team)
    reliable_cross_team_rejections = sum(
        not appearance_by_key[key].get("allowed") for key in expected_cross_team
    )
    reliable_cross_team_all_rejected = summary_keys_cover_edges and all(
        not appearance_by_key[key].get("allowed") for key in expected_cross_team
    )
    cross_team_rejection_reason_sound = summary_keys_cover_edges and all(
        key in expected_cross_team
        for key, row in appearance_by_key.items()
        if row.get("hard_rejection") == "cross_team"
    )
    decision_changes = [
        {
            "left_tracklet_key": key[0],
            "right_tracklet_key": key[1],
            "baseline": baseline_by_key[key].get("decision"),
            "appearance": appearance_by_key[key].get("decision"),
        }
        for key in common_keys
        if baseline_by_key[key].get("decision") != appearance_by_key[key].get("decision")
    ]
    semantic_tracks_equal = (
        len(baseline_tracks) == len(appearance_tracks)
        and [semantic_track(row) for row in baseline_tracks]
        == [semantic_track(row) for row in appearance_tracks]
    )

    checks = {
        "duplicate_free_edges": duplicate_free,
        "same_edge_keys": same_edge_keys,
        "hard_gate_parity": hard_gate_parity,
        "missing_appearance_fallback_exact": missing_fallback_exact,
        "duplicate_free_summaries": duplicate_free_summaries,
        "summary_keys_cover_edges": summary_keys_cover_edges,
        "cross_team_allowed_zero": cross_team_allowed == 0,
        "reliable_cross_team_all_rejected": reliable_cross_team_all_rejected,
        "cross_team_rejection_reason_sound": cross_team_rejection_reason_sound,
        "semantic_tracks_equal": semantic_tracks_equal,
        "appearance_exercised": bool(allowed_appearance),
    }
    required_checks = dict(checks)
    if not require_appearance:
        required_checks.pop("appearance_exercised")
    return {
        "schema_version": 1,
        "scope": "execution_contract_only",
        "accuracy_metrics": {
            "status": "not_evaluated_without_frozen_gt",
            "metrics": ["HOTA", "AssA", "IDF1", "IDsw", "pair_f1", "false_merge", "missed_merge"],
        },
        "counts": {
            "edges": len(appearance_edges),
            "allowed_edges": sum(bool(row.get("allowed")) for row in appearance_edges),
            "allowed_appearance_edges": len(allowed_appearance),
            "allowed_missing_appearance_edges": len(allowed_missing),
            "reliable_cross_team_pairs": len(expected_cross_team),
            "reliable_cross_team_rejections": reliable_cross_team_rejections,
            "cross_team_gate_rejections": cross_team_gate_rejections,
            "cross_team_allowed": cross_team_allowed,
            "baseline_track_rows": len(baseline_tracks),
            "appearance_track_rows": len(appearance_tracks),
        },
        "appearance_edges": [
            {
                "left_tracklet_key": row["left_tracklet_key"],
                "right_tracklet_key": row["right_tracklet_key"],
                "appearance_cosine": row.get("appearance_cosine"),
                "appearance_cost": row.get("appearance_cost"),
                "baseline_total_cost": baseline_by_key[edge_key(row)].get("total_cost"),
                "appearance_total_cost": row.get("total_cost"),
                "baseline_decision": baseline_by_key[edge_key(row)].get("decision"),
                "appearance_decision": row.get("decision"),
            }
            for row in allowed_appearance
        ],
        "decision_changes": decision_changes,
        "checks": checks,
        "passed": all(required_checks.values()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-edges", required=True, type=Path)
    parser.add_argument("--appearance-edges", required=True, type=Path)
    parser.add_argument("--baseline-tracks", required=True, type=Path)
    parser.add_argument("--appearance-tracks", required=True, type=Path)
    parser.add_argument("--summaries", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-appearance", action="store_true")
    parser.add_argument("--team-min-length", type=int, default=5)
    parser.add_argument("--team-confidence-min", type=float, default=0.8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.team_min_length < 1:
        raise ValueError("team-min-length must be positive")
    if not 0.0 <= args.team_confidence_min <= 1.0:
        raise ValueError("team-confidence-min must be between zero and one")
    inputs = {
        "baseline_edges": args.baseline_edges,
        "appearance_edges": args.appearance_edges,
        "baseline_tracks": args.baseline_tracks,
        "appearance_tracks": args.appearance_tracks,
        "summaries": args.summaries,
    }
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing input: {path}")
    report = validate(
        read_jsonl(args.baseline_edges),
        read_jsonl(args.appearance_edges),
        read_jsonl(args.baseline_tracks),
        read_jsonl(args.appearance_tracks),
        read_jsonl(args.summaries),
        require_appearance=args.require_appearance,
        team_min_length=args.team_min_length,
        team_confidence_min=args.team_confidence_min,
    )
    report["input_sha256"] = {name: sha256(path) for name, path in inputs.items()}
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as target:
            target.write(payload)
    else:
        print(payload, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
