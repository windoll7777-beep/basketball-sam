"""Evaluate the strong, stratified number-lock candidate on test11.

The algorithm consumes only tracklets, model reads, team evidence, the rebuilt
subject-safe crop manifest and orientation quality.  The owner-review fixture
is opened only after inference and is used solely for the known-failure smoke
score.  This is development evidence, not named-identity calibration or an
unseen/production promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TRACK_ATOMS = Path(__file__).resolve().parent
REPO_ROOT = TRACK_ATOMS.parents[3]
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from number_anchor_pipeline import (  # noqa: E402
    build_render_rows,
    build_safe_assignments,
    enrich_subject_safe_votes,
    load_jsonl,
)

DEFAULT_CONFIG = TRACK_ATOMS / "strong_number_anchor_test11_config.json"


class StrongNumberBenchmarkError(RuntimeError):
    """Fail-closed benchmark input or acceptance error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise StrongNumberBenchmarkError(f"JSON object required: {path}")
    return payload


def _reject_test10(value: object, *, path: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _reject_test10(child, path=(*path, str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_test10(child, path=(*path, str(index)))
    elif isinstance(value, str) and "test10" in value.lower():
        raise StrongNumberBenchmarkError(f"test10 path/value forbidden at {'.'.join(path)}")


def _load_bound(root: Path, binding: dict, description: str) -> Path:
    path = (root / str(binding["path"])).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise StrongNumberBenchmarkError(f"{description} escapes repository root") from exc
    if not path.is_file():
        raise StrongNumberBenchmarkError(f"missing {description}: {path}")
    actual = sha256_file(path)
    if actual != binding.get("sha256"):
        raise StrongNumberBenchmarkError(
            f"{description} checksum mismatch: expected {binding.get('sha256')}, got {actual}"
        )
    return path


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def evaluate(config_path: Path, output: Path, repo_root: Path = REPO_ROOT) -> dict:
    repo_root = repo_root.resolve()
    config_path = config_path.resolve()
    output = output.resolve()
    if "test10" in str(output).lower():
        raise StrongNumberBenchmarkError("test10 output path forbidden")
    if output.exists():
        raise StrongNumberBenchmarkError(f"output already exists: {output}")
    config = _read_json(config_path)
    if config.get("schema_version") != 1:
        raise StrongNumberBenchmarkError("config schema_version must be 1")
    if config.get("test10_opened") is not False:
        raise StrongNumberBenchmarkError("config must state test10_opened=false")
    if config.get("training_allowed") is not False:
        raise StrongNumberBenchmarkError("training must remain disabled")
    if config.get("production_promotion_allowed") is not False:
        raise StrongNumberBenchmarkError("production promotion must remain disabled")
    _reject_test10(config)

    bindings = config["inputs"]
    paths = {
        name: _load_bound(repo_root, binding, name)
        for name, binding in bindings.items()
    }
    # Inference inputs only.  The review fixture is deliberately not read here.
    tracklet_rows = load_jsonl(paths["tracklets"])
    vote_rows = enrich_subject_safe_votes(
        load_jsonl(paths["number_votes"]),
        load_jsonl(paths["subject_safe_manifest"]),
        load_jsonl(paths["orientation_scores"]),
    )
    team_rows = load_jsonl(paths["team_rows"])
    team_rosters = {
        str(team): [int(number) for number in numbers]
        for team, numbers in config["team_rosters"].items()
    }
    roster = sorted({number for numbers in team_rosters.values() for number in numbers})
    core = build_safe_assignments(
        tracklet_rows=tracklet_rows,
        vote_rows=vote_rows,
        team_rows=team_rows,
        game=str(config["game"]),
        roster=roster,
        team_rosters=team_rosters,
        overrides=None,
        strong_number_policy=config["strong_number_policy"],
    )

    # Labels are loaded only after the inference result is frozen in memory.
    review = _read_json(paths["owner_review_fixture"])
    if review.get("test10_opened") is not False:
        raise StrongNumberBenchmarkError("review fixture must state test10_opened=false")
    reviewed = review.get("tracklets", {})
    positive_tids = {
        int(tid) for tid, row in reviewed.items() if row.get("action") == "manual_lock"
    }
    rejected_by_tid = {
        int(tid): {int(number) for number in row.get("rejected_jersey_numbers", [])}
        for tid, row in reviewed.items()
    }
    assignments = core["assignments"]
    failures = []
    if set(assignments) - positive_tids:
        failures.append(f"unreviewed or rejected auto locks: {sorted(set(assignments) - positive_tids)}")
    for tid, rejected in sorted(rejected_by_tid.items()):
        if assignments.get(tid, {}).get("jersey_number") in rejected:
            failures.append(f"t{tid} received a reviewed-rejected number")
    for tid in sorted(positive_tids):
        expected = reviewed[str(tid)]
        actual = assignments.get(tid)
        if actual is None:
            failures.append(f"t{tid} strong reviewed anchor stayed pending")
            continue
        if actual.get("jersey_number") != int(expected["jersey_number"]):
            failures.append(f"t{tid} jersey mismatch")
        if actual.get("team") != str(expected["team"]):
            failures.append(f"t{tid} team mismatch")
        if actual.get("decision_tier") != "auto_number_strong":
            failures.append(f"t{tid} was not machine-locked by the strong policy")
    if core["manual_locked"]:
        failures.append("review overrides leaked into inference")

    render_rows = build_render_rows(tracklet_rows, assignments)
    if len(render_rows) != len(tracklet_rows):
        failures.append("observation conservation failed")
    if failures:
        raise StrongNumberBenchmarkError("; ".join(failures))

    assigned_observations = sum(
        1 for row in tracklet_rows if int(row["tracklet_id"]) in assignments
    )

    reviewed_results = {}
    for raw_tid, review_row in sorted(reviewed.items(), key=lambda item: int(item[0])):
        tid = int(raw_tid)
        key = f"{config['game']}::t{tid}"
        reviewed_results[raw_tid] = {
            "review_action": review_row.get("action"),
            "review_role": review_row.get("role"),
            "assignment": assignments.get(tid),
            "strong_evidence": core["lock_detail"].get(key),
            "team_evidence": core["team_evidence"].get(tid),
        }

    report = {
        "schema_version": 1,
        "passed": True,
        "benchmark_scope": config["benchmark_scope"],
        "game": config["game"],
        "test10_opened": False,
        "training_allowed": False,
        "production_promotion_allowed": False,
        "unseen_claim": False,
        "algorithm_received_review_fixture": False,
        "named_identity_calibration_available": False,
        "confidence_interpretation": (
            "Wilson lower bound measures repeated-read agreement only; it is not calibrated "
            "jersey-number correctness without game-disjoint named Gold"
        ),
        "inputs": {
            name: {"path": str(path.relative_to(repo_root)), "sha256": sha256_file(path)}
            for name, path in sorted(paths.items())
        },
        "counts": {
            "tracklets": len(core["spans"]),
            "observations": len(tracklet_rows),
            "raw_number_votes": len(load_jsonl(paths["number_votes"])),
            "subject_safe_votes": len(vote_rows),
            "auto_locked_tracklets": len(assignments),
            "pending_tracklets": len(core["pending"]),
            "auto_assigned_observations": assigned_observations,
            "auto_tracklet_coverage": round(len(assignments) / len(core["spans"]), 6),
            "auto_observation_coverage": round(assigned_observations / len(tracklet_rows), 6),
        },
        "automatic_assignments": {str(tid): row for tid, row in sorted(assignments.items())},
        "reviewed_smoke": reviewed_results,
        "strong_number_policy": config["strong_number_policy"],
    }
    output.mkdir(parents=True)
    report_path = output / "evaluation_report.json"
    _write_json(report_path, report)
    manifest = {
        "schema_version": 1,
        "passed": True,
        "test10_opened": False,
        "training_allowed": False,
        "production_promotion_allowed": False,
        "unseen_claim": False,
        "inputs": {
            "config": {"path": str(config_path.relative_to(repo_root)), "sha256": sha256_file(config_path)},
            "evaluator_source": {
                "path": str(Path(__file__).resolve().relative_to(repo_root)),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            **report["inputs"],
        },
        "outputs": {"evaluation_report.json": sha256_file(report_path)},
    }
    _write_json(output / "manifest.json", manifest)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = evaluate(args.config, args.output, args.repo_root)
    except (StrongNumberBenchmarkError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({
        "passed": report["passed"],
        "auto_locked_tracklets": report["counts"]["auto_locked_tracklets"],
        "automatic_assignments": report["automatic_assignments"],
        "test10_opened": report["test10_opened"],
        "production_promotion_allowed": report["production_promotion_allowed"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
