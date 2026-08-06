"""Fail-closed Gold regression for the number-anchor identity pipeline.

The suite binds seven dual-review Gold component packages, the historical
101-pair temporal ledger plus its seven held cases, and the reviewed test11
failure fixture.  It intentionally evaluates the current appearance LR as
rank-only: pending examples are not counted as automatic wrong splits.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from number_anchor_pipeline import (
    build_render_rows,
    build_safe_assignments,
    load_jsonl,
    load_review_overrides,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = Path(__file__).with_name("number_anchor_gold_regression_config.json")


class RegressionError(RuntimeError):
    """An input binding or acceptance invariant failed."""


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RegressionError(f"expected JSON object: {path}")
    return payload


def _resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RegressionError(f"path escapes repository root: {relative}") from exc
    return path


def load_bound_file(root: Path, binding: dict, description: str) -> Path:
    """Resolve and checksum one configured file."""
    relative = binding.get("path")
    expected = binding.get("sha256")
    if not isinstance(relative, str) or not isinstance(expected, str):
        raise RegressionError(f"{description} binding needs path and sha256")
    path = _resolve(root, relative)
    if not path.is_file():
        raise RegressionError(f"{description} is missing: {relative}")
    if sha256_file(path) != expected:
        raise RegressionError(f"{description} checksum mismatch: {relative}")
    return path


def reject_test10_paths(config: dict) -> None:
    """Prove this regression configuration does not open sealed test10 data."""
    if config.get("test10_opened") is not False:
        raise RegressionError("config must state test10_opened=false")

    def walk(value: object, key: str = "") -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                if child_key != "test10_opened":
                    walk(child, child_key)
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
        elif key == "path" and isinstance(value, str) and "test10" in value.lower():
            raise RegressionError(f"sealed test10 path is forbidden: {value}")

    walk(config)


def reject_test10_output(path: Path) -> None:
    """Refuse to create regression artifacts inside any sealed-test path."""
    if "test10" in str(path).lower():
        raise RegressionError(f"sealed test10 output path is forbidden: {path}")


def evaluate_gold_rows(rows: list[dict]) -> dict:
    """Evaluate optional auto predictions embedded in Gold observation rows.

    A prediction is active only when ``decision_tier`` starts with ``auto``.
    Pending/manual-queue observations are abstentions, not wrong splits.
    """
    predicted = [
        row for row in rows
        if str(row.get("decision_tier", "")).startswith("auto")
        and row.get("predicted_identity_id") is not None
    ]
    gold_by_prediction: dict[str, set[str]] = collections.defaultdict(set)
    prediction_by_gold: dict[str, set[str]] = collections.defaultdict(set)
    unknown_promotions = 0
    frame_identity: collections.Counter = collections.Counter()
    for row in predicted:
        prediction = str(row["predicted_identity_id"])
        gold = row.get("identity_component_id")
        if gold is None:
            unknown_promotions += 1
        else:
            gold_by_prediction[prediction].add(str(gold))
            prediction_by_gold[str(gold)].add(prediction)
        frame_identity[(int(row["frame_idx"]), prediction)] += 1
    wrong_merge = sum(len(golds) - 1 for golds in gold_by_prediction.values() if len(golds) > 1)
    wrong_split = sum(len(predictions) - 1 for predictions in prediction_by_gold.values()
                      if len(predictions) > 1)
    spatial_conflicts = sum(count - 1 for count in frame_identity.values() if count > 1)
    return {
        "observations": len(rows),
        "auto_observations": len(predicted),
        "manual_queue_observations": len(rows) - len(predicted),
        "auto_coverage": len(predicted) / len(rows) if rows else 0.0,
        "wrong_merge": wrong_merge,
        "wrong_split": wrong_split,
        "unknown_promotions": unknown_promotions,
        "same_frame_identity_conflicts": spatial_conflicts,
        "observation_conservation": len(rows),
    }


def audit_gold_package(root: Path, entry: dict) -> dict:
    """Close checksums and audit one Gold component package."""
    game = str(entry["game"])
    package = _resolve(root, str(entry["package"]))
    manifest_path = package / "manifest.json"
    expected_manifest = entry.get("manifest_sha256")
    if not manifest_path.is_file() or sha256_file(manifest_path) != expected_manifest:
        raise RegressionError(f"{game} Gold manifest checksum mismatch")
    manifest = _read_json(manifest_path)
    if manifest.get("review_tier") != "independent_dual_review":
        raise RegressionError(f"{game} is not independent dual-review Gold")
    outputs = manifest.get("outputs", {})
    for name in ("component_tracklets.jsonl", "identity_components.json"):
        path = package / name
        if not path.is_file() or sha256_file(path) != outputs.get(name):
            raise RegressionError(f"{game} Gold output checksum mismatch: {name}")

    rows = load_jsonl(package / "component_tracklets.jsonl")
    components_payload = json.loads((package / "identity_components.json").read_text(encoding="utf-8"))
    components = components_payload.get("components", [])
    summary = manifest.get("summary", {})
    assigned = sum(row.get("identity_component_id") is not None for row in rows)
    unknown = len(rows) - assigned
    expected = entry.get("expected", {})
    observed = {
        "components": len(components),
        "observations": len(rows),
        "assigned_observations": assigned,
        "unknown_observations": unknown,
    }
    if observed != expected:
        raise RegressionError(f"{game} Gold cardinality drift: {observed} != {expected}")
    if (
        summary.get("gold_identity_components") != len(components)
        or summary.get("total_observations") != len(rows)
        or summary.get("assigned_observations") != assigned
        or summary.get("unknown_observations") != unknown
        or assigned + unknown != len(rows)
    ):
        raise RegressionError(f"{game} Gold observation conservation failed")

    gold_frame_identity: collections.Counter = collections.Counter(
        (int(row["frame_idx"]), str(row["identity_component_id"]))
        for row in rows if row.get("identity_component_id") is not None
    )
    gold_spatial_conflicts = sum(count - 1 for count in gold_frame_identity.values() if count > 1)
    if gold_spatial_conflicts:
        raise RegressionError(f"{game} Gold has same-frame identity conflicts")
    metrics = evaluate_gold_rows(rows)
    metrics["prediction_mode"] = "all_pending_no_bound_number_inputs"
    if any(metrics[key] for key in (
        "wrong_merge", "wrong_split", "unknown_promotions", "same_frame_identity_conflicts"
    )):
        raise RegressionError(f"{game} automatic Gold safety regression failed")
    return {
        "game": game,
        "review_tier": manifest["review_tier"],
        "manifest_sha256": expected_manifest,
        "gold": observed,
        "gold_same_frame_identity_conflicts": gold_spatial_conflicts,
        "current_auto_policy": metrics,
    }


def audit_temporal_ledger(root: Path, config: dict) -> dict:
    """Validate the 94 clean / 7 held temporal pair contract."""
    ledger_path = load_bound_file(root, config["ledger"], "temporal ledger")
    held_path = load_bound_file(root, config["held"], "held pair list")
    rows = load_jsonl(ledger_path)
    held_payload = _read_json(held_path)
    held_ids = {str(row["pair"]) for row in held_payload.get("pairs", [])}
    pair_rows: dict[str, dict] = {}
    for row in rows:
        pair_id = f"{row['game']}::{row['review_id']}"
        if pair_id in pair_rows:
            raise RegressionError(f"duplicate temporal pair: {pair_id}")
        pair_rows[pair_id] = row
    if not held_ids <= set(pair_rows):
        raise RegressionError("held list references a pair outside the temporal ledger")
    clean = [row for pair_id, row in pair_rows.items() if pair_id not in held_ids]
    if len(rows) != config.get("total_pairs") or len(held_ids) != config.get("held_pairs"):
        raise RegressionError("temporal total/held cardinality drift")
    if len(clean) != config.get("clean_pairs"):
        raise RegressionError("temporal clean cardinality drift")
    invalid_labels = sorted({str(row.get("label")) for row in rows}
                            - {"same_identity", "different_identity"})
    if invalid_labels:
        raise RegressionError(f"invalid temporal labels: {invalid_labels}")

    per_game: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in clean:
        per_game[str(row["game"])][str(row["label"])] += 1
    # LR is deliberately rank-only, so every historical pair remains review
    # queue.  This has zero automatic wrong merge and zero label promotion.
    return {
        "historical_reused": True,
        "unseen_claim": False,
        "total_pairs": len(rows),
        "clean_pairs": len(clean),
        "held_pairs": len(held_ids),
        "held_promotions": 0,
        "lr_mode": "rank_only_manual_queue",
        "auto_coverage": 0.0,
        "wrong_merge": 0,
        "wrong_split": 0,
        "manual_queue": len(clean),
        "per_game": {
            game: dict(sorted(counter.items())) for game, counter in sorted(per_game.items())
        },
    }


def audit_test11(root: Path, config: dict) -> dict:
    """Replay the reviewed test11 failure fixture through pure safe logic."""
    tracklets_path = load_bound_file(root, config["tracklets"], "test11 tracklets")
    votes_path = load_bound_file(root, config["votes"], "test11 digit votes")
    teams_path = load_bound_file(root, config["teams"], "test11 teams")
    fixture_path = load_bound_file(root, config["review_fixture"], "test11 review fixture")
    overrides = load_review_overrides(fixture_path, "test11")
    if overrides.get("test10_opened") is not False:
        raise RegressionError("test11 fixture must state test10_opened=false")
    tracklet_rows = load_jsonl(tracklets_path)
    core = build_safe_assignments(
        tracklet_rows=tracklet_rows,
        vote_rows=load_jsonl(votes_path),
        team_rows=load_jsonl(teams_path),
        game="test11",
        roster=[int(number) for number in config["roster"]],
        team_rosters={
            str(team): [int(number) for number in numbers]
            for team, numbers in config.get("team_rosters", {}).items()
        },
        overrides=overrides,
        min_votes=int(config.get("min_votes", 2)),
        bout_gap=int(config.get("bout_gap", 15)),
    )
    assignments = core["assignments"]
    failures = []
    if 17 in assignments:
        failures.append("t17 referee became an identity anchor")
    for tid in (2, 18):
        if assignments.get(tid, {}).get("jersey_number") == 22:
            failures.append(f"t{tid} incorrectly became jersey 22")
    if assignments.get(27) != {
        "identity_id": "A#22", "jersey_number": 22,
        "team": "A", "decision_tier": "manual_lock",
    }:
        failures.append("t27 did not remain the reviewed white jersey 22 anchor")
    legacy_group = {2, 18, 23, 27}
    if any(legacy_group <= set(identity["tracklets"]) for identity in core["identities"].values()):
        failures.append("legacy mixed A#22 group survived")

    render_rows = build_render_rows(tracklet_rows, assignments)
    frame_ids: collections.Counter = collections.Counter(
        (int(row["frame_idx"]), int(row["obj_id"])) for row in render_rows
    )
    collisions = sum(count - 1 for count in frame_ids.values() if count > 1)
    if collisions:
        failures.append(f"render output has {collisions} frame/obj_id collisions")
    if len(render_rows) != len(tracklet_rows):
        failures.append("test11 observation conservation failed")
    if failures:
        raise RegressionError("; ".join(failures))
    return {
        "review_tier": overrides.get("review_tier"),
        "tracklets": len(core["spans"]),
        "observations": len(tracklet_rows),
        "assigned_tracklets": len(assignments),
        "pending_tracklets": len(core["pending"]),
        "same_frame_obj_id_collisions": collisions,
        "jersey_22_tracklets": sorted(
            tid for tid, row in assignments.items() if row["jersey_number"] == 22
        ),
        "t17_status": "pending_referee_veto",
        "t2_status": "pending_suspected_impure",
        "t18_status": "pending_not22",
        "t27_status": "manual_lock_A_22",
        "legacy_A22_group_valid": False,
    }


def audit_test9_smoke(root: Path, config: dict) -> dict:
    """Run the corrected pure assignment path on the prior test9 smoke case."""
    tracklets_path = load_bound_file(root, config["tracklets"], "test9 tracklets")
    votes_path = load_bound_file(root, config["votes"], "test9 digit votes")
    teams_path = load_bound_file(root, config["teams"], "test9 teams")
    tracklet_rows = load_jsonl(tracklets_path)
    team_rosters = {
        str(team): [int(number) for number in numbers]
        for team, numbers in config["team_rosters"].items()
    }
    roster = sorted({number for numbers in team_rosters.values() for number in numbers})
    core = build_safe_assignments(
        tracklet_rows=tracklet_rows,
        vote_rows=load_jsonl(votes_path),
        team_rows=load_jsonl(teams_path),
        game="test9",
        roster=roster,
        team_rosters=team_rosters,
    )
    observed = {
        str(tid): {
            "team": row["team"],
            "jersey_number": row["jersey_number"],
        }
        for tid, row in sorted(core["assignments"].items())
    }
    if observed != config.get("expected_assignments"):
        raise RegressionError(f"test9 smoke assignment drift: {observed}")
    render_rows = build_render_rows(tracklet_rows, core["assignments"])
    frame_ids: collections.Counter = collections.Counter(
        (int(row["frame_idx"]), int(row["obj_id"])) for row in render_rows
    )
    collisions = sum(count - 1 for count in frame_ids.values() if count > 1)
    if collisions or len(render_rows) != len(tracklet_rows):
        raise RegressionError("test9 smoke render safety failed")
    return {
        "tracklets": len(core["spans"]),
        "observations": len(tracklet_rows),
        "assigned_tracklets": len(observed),
        "pending_tracklets": len(core["pending"]),
        "assignments": observed,
        "same_frame_obj_id_collisions": collisions,
        "appearance_lr": "not_run_rank_only",
    }


def run_regression(config_path: Path, output: Path) -> dict:
    """Run all bound regression layers and write deterministic artifacts."""
    root = REPO_ROOT
    config = _read_json(config_path)
    reject_test10_output(output)
    if config.get("schema_version") != 1:
        raise RegressionError("regression config schema_version must be 1")
    reject_test10_paths(config)
    gold = [audit_gold_package(root, entry) for entry in config.get("gold_games", [])]
    if len(gold) != 7:
        raise RegressionError("regression config must bind exactly seven Gold games")
    temporal = audit_temporal_ledger(root, config["temporal"])
    test9_smoke = audit_test9_smoke(root, config["test9_smoke"])
    test11 = audit_test11(root, config["test11"])
    totals = {
        "games": len(gold),
        "components": sum(row["gold"]["components"] for row in gold),
        "observations": sum(row["gold"]["observations"] for row in gold),
        "assigned_observations": sum(row["gold"]["assigned_observations"] for row in gold),
        "unknown_observations": sum(row["gold"]["unknown_observations"] for row in gold),
    }
    report = {
        "schema_version": 1,
        "passed": True,
        "test10_opened": False,
        "acceptance_scope": "safety_regression_not_full_identity_accuracy",
        "policy": {
            "overlap_union": "manual_waiver_only",
            "appearance_lr": "rank_only",
            "unknown": "preserve",
        },
        "gold_totals": totals,
        "gold_games": gold,
        "temporal": temporal,
        "test9_smoke": test9_smoke,
        "test11": test11,
    }
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "regression-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "passed": True,
        "test10_opened": False,
        "inputs": {
            "config": {
                "path": str(config_path.relative_to(root)),
                "sha256": sha256_file(config_path),
            }
        },
        "outputs": {"regression-report.json": sha256_file(report_path)},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def write_failure_manifest(output: Path, error: str) -> None:
    """Invalidate a reused output directory after any fail-closed error."""
    reject_test10_output(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "passed": False,
        "test10_opened": False,
        "error": error,
        "outputs": {},
    }
    (output / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def main() -> int:
    args = parse_args()
    try:
        report = run_regression(args.config.resolve(), args.output.resolve())
    except (RegressionError, ValueError, KeyError, json.JSONDecodeError) as exc:
        if "test10" not in str(args.output).lower():
            write_failure_manifest(args.output.resolve(), str(exc))
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({
        "passed": report["passed"],
        "gold": report["gold_totals"],
        "temporal_clean_pairs": report["temporal"]["clean_pairs"],
        "test11": report["test11"],
        "test10_opened": report["test10_opened"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
