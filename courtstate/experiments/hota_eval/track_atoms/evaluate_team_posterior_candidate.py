"""Evaluate per-observation team posterior + reject option on test11."""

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

from number_anchor_pipeline import load_jsonl  # noqa: E402
from team_posterior import (  # noqa: E402
    extract_observation_features,
    fit_team_posterior,
    sha256_file,
    summarize_track_team,
)

DEFAULT_CONFIG = TRACK_ATOMS / "team_posterior_test11_config.json"


class TeamPosteriorBenchmarkError(RuntimeError):
    """Fail-closed team-posterior benchmark error."""


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TeamPosteriorBenchmarkError(f"JSON object required: {path}")
    return payload


def _reject_test10(value: object, path: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _reject_test10(child, (*path, str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_test10(child, (*path, str(index)))
    elif isinstance(value, str) and "test10" in value.lower():
        raise TeamPosteriorBenchmarkError(f"test10 path/value forbidden at {'.'.join(path)}")


def _load_bound(root: Path, binding: dict, description: str) -> Path:
    path = (root / str(binding["path"])).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise TeamPosteriorBenchmarkError(f"{description} escapes repository root") from exc
    if not path.is_file():
        raise TeamPosteriorBenchmarkError(f"missing {description}: {path}")
    actual = sha256_file(path)
    if actual != binding.get("sha256"):
        raise TeamPosteriorBenchmarkError(
            f"{description} checksum mismatch: expected {binding.get('sha256')}, got {actual}"
        )
    return path


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _label_runs(rows: list[dict]) -> list[dict]:
    runs = []
    for row in sorted(rows, key=lambda item: int(item["frame_idx"])):
        label = row["team"] if row["status"] == "accepted" else row["status"]
        if not runs or runs[-1]["label"] != label:
            runs.append({
                "start_frame": int(row["frame_idx"]),
                "end_frame": int(row["frame_idx"]),
                "label": label,
            })
        else:
            runs[-1]["end_frame"] = int(row["frame_idx"])
    return runs


def evaluate(config_path: Path, output: Path, repo_root: Path = REPO_ROOT) -> dict:
    repo_root = repo_root.resolve()
    config_path = config_path.resolve()
    output = output.resolve()
    if "test10" in str(output).lower():
        raise TeamPosteriorBenchmarkError("test10 output path forbidden")
    if output.exists():
        raise TeamPosteriorBenchmarkError(f"output already exists: {output}")
    config = _read_json(config_path)
    if config.get("schema_version") != 1:
        raise TeamPosteriorBenchmarkError("config schema_version must be 1")
    for key in ("test10_opened", "training_allowed", "production_promotion_allowed"):
        if config.get(key) is not False:
            raise TeamPosteriorBenchmarkError(f"config must state {key}=false")
    _reject_test10(config)

    paths = {
        name: _load_bound(repo_root, binding, name)
        for name, binding in config["inputs"].items()
    }
    frames_dir = (repo_root / str(config["frames_dir"])).resolve()
    try:
        frames_dir.relative_to(repo_root)
    except ValueError as exc:
        raise TeamPosteriorBenchmarkError("frames_dir escapes repository root") from exc
    if not frames_dir.is_dir():
        raise TeamPosteriorBenchmarkError(f"missing frames_dir: {frames_dir}")

    tracklets = load_jsonl(paths["tracklets"])
    feature_rows, frame_hashes = extract_observation_features(tracklets, frames_dir)
    if len(frame_hashes) != int(config["expected_source_frames"]):
        raise TeamPosteriorBenchmarkError("source frame count mismatch")
    strong_report = _read_json(paths["strong_number_report"])
    if strong_report.get("test10_opened") is not False:
        raise TeamPosteriorBenchmarkError("strong-number report must state test10_opened=false")
    anchors = {
        int(tid): str(row["team"])
        for tid, row in strong_report.get("automatic_assignments", {}).items()
        if row.get("decision_tier") == "auto_number_strong" and row.get("team") in {"A", "B"}
    }
    if not anchors:
        raise TeamPosteriorBenchmarkError("no strong automatic team anchor available")

    predictions, model = fit_team_posterior(
        feature_rows,
        anchors,
        **config["mixture_policy"],
    )
    track_summary = summarize_track_team(predictions, **config["track_policy"])
    # The owner fixture is a score-only input and is opened after inference.
    owner_review = _read_json(paths["owner_review_fixture"])
    if owner_review.get("test10_opened") is not False:
        raise TeamPosteriorBenchmarkError("owner review must state test10_opened=false")

    failures = []
    if track_summary.get(2, {}).get("status") != "suspected_team_transition":
        failures.append("t2 did not retain its A/B transition evidence")
    if track_summary.get(17, {}).get("status") != "outlier":
        failures.append("t17 did not enter the team/role outlier reject option")
    if track_summary.get(27, {}).get("status") != "accepted":
        failures.append("t27 stable team evidence was rejected")
    if track_summary.get(27, {}).get("team") != "A":
        failures.append("t27 strong anchor did not orient its component to team A")
    if failures:
        raise TeamPosteriorBenchmarkError("; ".join(failures))

    status_counts = {}
    for row in predictions:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    track_status_counts = {}
    for row in track_summary.values():
        track_status_counts[row["status"]] = track_status_counts.get(row["status"], 0) + 1
    by_track = {}
    for row in predictions:
        by_track.setdefault(int(row["tracklet_id"]), []).append(row)
    reviewed_smoke = {
        str(tid): {
            "owner_role": owner_review["tracklets"][str(tid)].get("role"),
            "summary": track_summary[tid],
            "label_runs": _label_runs(by_track[tid]),
        }
        for tid in (2, 17, 18, 27)
    }

    output.mkdir(parents=True)
    features_path = output / "team_features.jsonl"
    predictions_path = output / "team_posteriors.jsonl"
    _write_jsonl(features_path, feature_rows)
    _write_jsonl(predictions_path, predictions)
    report = {
        "schema_version": 1,
        "passed": True,
        "benchmark_scope": config["benchmark_scope"],
        "test10_opened": False,
        "training_allowed": False,
        "production_promotion_allowed": False,
        "unseen_claim": False,
        "algorithm_received_owner_review": False,
        "team_probability_calibrated": False,
        "probability_interpretation": "unsupervised GMM component posterior, not team correctness",
        "strong_anchors": {str(tid): team for tid, team in sorted(anchors.items())},
        "model": model,
        "counts": {
            "observations": len(tracklets),
            "feature_rows": len(feature_rows),
            "source_frames": len(frame_hashes),
            "observation_status": dict(sorted(status_counts.items())),
            "track_status": dict(sorted(track_status_counts.items())),
        },
        "reviewed_smoke": reviewed_smoke,
        "track_summary": {str(tid): row for tid, row in sorted(track_summary.items())},
        "source_frame_sha256": frame_hashes,
    }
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
            **{
                name: {"path": str(path.relative_to(repo_root)), "sha256": sha256_file(path)}
                for name, path in sorted(paths.items())
            },
        },
        "frames_dir": str(frames_dir.relative_to(repo_root)),
        "source_frame_sha256": frame_hashes,
        "outputs": {
            "evaluation_report.json": sha256_file(report_path),
            "team_features.jsonl": sha256_file(features_path),
            "team_posteriors.jsonl": sha256_file(predictions_path),
        },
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
    except (TeamPosteriorBenchmarkError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({
        "passed": report["passed"],
        "counts": report["counts"],
        "test10_opened": report["test10_opened"],
        "production_promotion_allowed": report["production_promotion_allowed"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
