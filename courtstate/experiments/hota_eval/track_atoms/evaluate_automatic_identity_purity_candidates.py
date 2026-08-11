"""Evaluate frozen impurity-split candidates against dual-review Gold components.

This is a candidate-precision audit, not a detector-recall claim.  A candidate
is judged only when both stable endpoint observations exist in the bound Gold
scope and have assigned identity components.  Same-component endpoints are
wrong cuts; different-component endpoints are correct cuts; everything else
remains unknown/outside.  The script never applies a cut to production data.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _audit_gold_game,
    _raw_track_key,
    _read_json,
    _read_jsonl,
    _reject_test10,
    _verify_file,
    _write_json,
    sha256_file,
)

DEFAULT_CONFIG = Path(__file__).with_name("automatic_identity_purity_benchmark_config.json")


class PurityBenchmarkError(ReadinessError):
    """A benchmark binding or candidate/Gold contract is invalid."""


def _gold_endpoint_index(rows: list[dict], game: str) -> dict[tuple[str, int], str | None]:
    grouped: dict[tuple[str, int], set[str | None]] = collections.defaultdict(set)
    for row in rows:
        raw = _raw_track_key(row)
        frame = row.get("frame_idx")
        if raw is None or not isinstance(frame, int):
            raise PurityBenchmarkError(f"{game} Gold row lacks raw track/frame")
        component = row.get("identity_component_id")
        grouped[(raw, frame)].add(str(component) if component is not None else None)
    invalid = [key for key, components in grouped.items() if len(components) != 1]
    if invalid:
        raise PurityBenchmarkError(
            f"{game} Gold has ambiguous endpoint membership: {invalid[:3]}"
        )
    return {key: next(iter(components)) for key, components in grouped.items()}


def _audit_candidate_report(
    repo_root: Path,
    binding: dict,
    gold_entry: dict,
) -> dict:
    game = str(binding.get("game", ""))
    if not game:
        raise PurityBenchmarkError("candidate report binding has no game")
    _reject_test10(game, "candidate game")
    report_path, report_sha = _verify_file(
        repo_root, binding, f"{game} candidate report"
    )
    report = _read_json(report_path, f"{game} candidate report")
    if report.get("schema_version") != 1 or report.get("advisory_only") is not True:
        raise PurityBenchmarkError(f"{game} candidate report is not advisory schema v1")
    candidates = report.get("candidates")
    if not isinstance(candidates, list):
        raise PurityBenchmarkError(f"{game} candidate report has no candidate list")
    summary = report.get("summary")
    if not isinstance(summary, dict) or summary.get(
        "boundary_candidates_after_suppression"
    ) != len(candidates):
        raise PurityBenchmarkError(f"{game} candidate summary count mismatch")
    inputs = report.get("inputs")
    if not isinstance(inputs, dict):
        raise PurityBenchmarkError(f"{game} candidate report has no inputs")
    tracklets_path, tracklets_sha = _verify_file(
        repo_root, inputs.get("tracklets"), f"{game} candidate source tracklets"
    )
    frames_manifest_binding = inputs.get("frames_manifest")
    frames_manifest = None
    if isinstance(frames_manifest_binding, dict):
        frames_path, frames_sha = _verify_file(
            repo_root,
            frames_manifest_binding,
            f"{game} candidate frame manifest",
        )
        frames_manifest = {"path": str(frames_path), "sha256": frames_sha}

    gold_audit = _audit_gold_game(repo_root, gold_entry)
    gold_path = Path(gold_audit["bindings"]["component_tracklets.jsonl"]["path"])
    gold_rows = _read_jsonl(gold_path, f"{game} Gold component rows")
    gold_index = _gold_endpoint_index(gold_rows, game)

    classified = []
    counts: collections.Counter[str] = collections.Counter()
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise PurityBenchmarkError(f"{game} candidate {index} is not an object")
        raw = candidate.get("tracklet_key")
        left_frame = candidate.get("left_stable_frame")
        right_frame = candidate.get("right_stable_frame")
        if not isinstance(raw, str) or not isinstance(left_frame, int) or not isinstance(
            right_frame, int
        ):
            raise PurityBenchmarkError(f"{game} candidate {index} lacks endpoint keys")
        left_component = gold_index.get((raw, left_frame))
        right_component = gold_index.get((raw, right_frame))
        reason = None
        if left_frame >= right_frame:
            verdict = "unknown_or_outside"
            reason = "non_chronological_stable_endpoints"
        elif (raw, left_frame) not in gold_index or (raw, right_frame) not in gold_index:
            verdict = "unknown_or_outside"
            reason = "stable_endpoint_outside_gold_scope"
        elif left_component is None or right_component is None:
            verdict = "unknown_or_outside"
            reason = "stable_endpoint_is_gold_unknown"
        elif left_component == right_component:
            verdict = "wrong_cut_same_component"
        else:
            verdict = "correct_cut_different_component"
        counts[verdict] += 1
        classified.append(
            {
                "candidate_index": index,
                "left_component": left_component,
                "left_stable_frame": left_frame,
                "reason": reason,
                "right_component": right_component,
                "right_stable_frame": right_frame,
                "score": candidate.get("score"),
                "tracklet_key": raw,
                "verdict": verdict,
            }
        )

    judged = counts["wrong_cut_same_component"] + counts[
        "correct_cut_different_component"
    ]
    return {
        "bindings": {
            "candidate_report": {"path": str(report_path), "sha256": report_sha},
            "candidate_source_tracklets": {
                "path": str(tracklets_path),
                "sha256": tracklets_sha,
            },
            "gold_manifest": gold_audit["bindings"]["manifest"],
            "gold_rows": gold_audit["bindings"]["component_tracklets.jsonl"],
            "frames_manifest": frames_manifest,
        },
        "candidate_generation_replayable": frames_manifest is not None,
        "candidate_precision": (
            counts["correct_cut_different_component"] / judged if judged else None
        ),
        "candidates": classified,
        "game": game,
        "parameters": report.get("parameters"),
        "summary": {
            "candidates": len(candidates),
            "correct_cut_different_component": counts[
                "correct_cut_different_component"
            ],
            "judged_candidates": judged,
            "unknown_or_outside": counts["unknown_or_outside"],
            "wrong_cut_same_component": counts["wrong_cut_same_component"],
        },
    }


def evaluate_purity_candidates(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "purity benchmark config")
    config = _read_json(config_path, "purity benchmark config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise PurityBenchmarkError(
            "purity benchmark config must be schema v1 with test10_opened=false"
        )
    gold_config_path, gold_config_sha = _verify_file(
        repo_root, config.get("gold_config"), "Gold regression config"
    )
    gold_config = _read_json(gold_config_path, "Gold regression config")
    if gold_config.get("test10_opened") is not False:
        raise PurityBenchmarkError("Gold config must state test10_opened=false")
    gold_entries = gold_config.get("gold_games")
    if not isinstance(gold_entries, list):
        raise PurityBenchmarkError("Gold config has no games")
    gold_by_game = {str(entry.get("game")): entry for entry in gold_entries}

    candidate_bindings = config.get("candidate_reports")
    if not isinstance(candidate_bindings, list) or not candidate_bindings:
        raise PurityBenchmarkError("purity benchmark binds no candidate reports")
    games = []
    seen = set()
    parameters = None
    for binding in candidate_bindings:
        if not isinstance(binding, dict):
            raise PurityBenchmarkError("candidate report binding must be an object")
        game = str(binding.get("game", ""))
        if game in seen:
            raise PurityBenchmarkError(f"duplicate candidate game: {game}")
        if game not in gold_by_game:
            raise PurityBenchmarkError(f"candidate game has no Gold package: {game}")
        seen.add(game)
        audited = _audit_candidate_report(repo_root, binding, gold_by_game[game])
        if parameters is None:
            parameters = audited["parameters"]
        elif audited["parameters"] != parameters:
            raise PurityBenchmarkError("candidate reports do not share frozen parameters")
        games.append(audited)

    totals: collections.Counter[str] = collections.Counter()
    for game in games:
        totals.update(game["summary"])
    judged = totals["judged_candidates"]
    precision = totals["correct_cut_different_component"] / judged if judged else None
    wrong_cut = totals["wrong_cut_same_component"]
    candidate_generation_replayable = all(
        game["candidate_generation_replayable"] for game in games
    )
    promotion_allowed = judged > 0 and wrong_cut == 0 and candidate_generation_replayable
    return {
        "advisory_only": True,
        "candidate_precision": precision,
        "detector_boundary_recall": None,
        "games": games,
        "gold_eligible": False,
        "input_binding_complete": candidate_generation_replayable,
        "inputs": {
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
            "gold_config": {
                "path": str(gold_config_path),
                "sha256": gold_config_sha,
            },
        },
        "parameters": parameters,
        "production_change_allowed": False,
        "promotion_allowed": promotion_allowed,
        "schema_version": 1,
        "scope": "candidate_precision_only_non_candidates_unreviewed",
        "summary": {
            "candidates": totals["candidates"],
            "correct_cut_different_component": totals[
                "correct_cut_different_component"
            ],
            "games": len(games),
            "judged_candidates": judged,
            "unknown_or_outside": totals["unknown_or_outside"],
            "wrong_cut_same_component": wrong_cut,
        },
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _reject_test10(args.output, "purity benchmark output")
        if args.output.exists():
            raise PurityBenchmarkError(f"output already exists: {args.output}")
        report = evaluate_purity_candidates(args.config.resolve(), args.repo_root.resolve())
        args.output.mkdir(parents=True)
        report_path = args.output / "purity_candidate_evaluation.json"
        _write_json(report_path, report)
        manifest = {
            "advisory_only": True,
            "inputs": report["inputs"],
            "outputs": {report_path.name: sha256_file(report_path)},
            "production_change_allowed": False,
            "promotion_allowed": report["promotion_allowed"],
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        print(
            "purity candidate audit: "
            f"judged={report['summary']['judged_candidates']} "
            f"wrong_cut={report['summary']['wrong_cut_same_component']} "
            f"promotion_allowed={report['promotion_allowed']}",
            flush=True,
        )
        return 0 if report["promotion_allowed"] else 1
    except (PurityBenchmarkError, ReadinessError) as exc:
        print(f"purity candidate audit failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
