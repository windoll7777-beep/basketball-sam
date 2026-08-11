"""Evaluate the official GTA SportsMOT OSNet connector on owner cross-track Gold.

The official all-pairs mean cosine distance is replayed from a checksum-bound
feature cache.  The SportsMOT default threshold is reported as a transfer
baseline, never copied into production.  Leave-one-game-out thresholds and a
spatial-hard-negative constraint graph use the same metrics as the frozen
handcrafted baselines.  Test10 remains sealed.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    _verify_file,
    _write_json,
    sha256_file,
)
from evaluate_cross_track_connector_baselines import (
    ConnectorBenchmarkError,
    _constraint_graph,
    _equivalence_closure,
    _load_dataset,
    _manifest_output,
    _method_result,
    _metrics,
    _prediction_rows,
    _threshold_curve,
    _zero_wrong_merge_threshold,
)


DEFAULT_CONFIG = Path(__file__).with_name("gta_official_connector_benchmark_config.json")


class GTAConnectorError(ConnectorBenchmarkError):
    """A GTA feature, score, or benchmark binding is invalid."""


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _finite(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GTAConnectorError(f"{description} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise GTAConnectorError(f"{description} must be finite")
    return result


def _load_inputs(config_path: Path, repo_root: Path) -> tuple[dict, dict, list[dict]]:
    _reject_test10(config_path, "GTA connector benchmark config")
    config = _read_json(config_path, "GTA connector benchmark config")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or config.get("test10_opened") is not False
    ):
        raise GTAConnectorError(
            "GTA connector config must be schema v1 CBA with test10_opened=false"
        )
    base_path, base_sha = _verify_file(
        repo_root, config.get("base_connector_config"), "base connector config"
    )
    data = _load_dataset(base_path, repo_root)
    default_threshold = _finite(
        config.get("official_default_merge_distance_threshold"),
        "official default merge threshold",
    )
    if default_threshold != 0.4:
        raise GTAConnectorError("official GTA default connector threshold must remain 0.4")

    cache_manifest_path, cache_manifest_sha = _verify_file(
        repo_root, config.get("feature_cache_manifest"), "GTA feature cache manifest"
    )
    cache_manifest = _read_json(cache_manifest_path, "GTA feature cache manifest")
    if (
        cache_manifest.get("schema_version") != 1
        or cache_manifest.get("advisory_only") is not True
        or cache_manifest.get("test10_opened") is not False
        or cache_manifest.get("production_change_allowed") is not False
        or cache_manifest.get("training_allowed") is not False
        or cache_manifest.get("unseen_claim") is not False
    ):
        raise GTAConnectorError("GTA feature cache manifest safety flags mismatch")
    cache_base = cache_manifest.get("inputs", {}).get("base_connector_config")
    bound_base_path, bound_base_sha = _verify_file(
        repo_root, cache_base, "GTA feature cache bound base config"
    )
    if bound_base_path != base_path or bound_base_sha != base_sha:
        raise GTAConnectorError("GTA feature cache/base connector config mismatch")
    features_path, features_sha = _manifest_output(
        cache_manifest_path,
        cache_manifest,
        "gta_official_features.jsonl",
        "GTA feature cache",
    )
    cache_report_path, cache_report_sha = _manifest_output(
        cache_manifest_path,
        cache_manifest,
        "feature_cache_report.json",
        "GTA feature cache",
    )
    cache_report = _read_json(cache_report_path, "GTA feature cache report")
    if (
        cache_report.get("schema_version") != 1
        or cache_report.get("device") != "cpu"
        or cache_report.get("test10_opened") is not False
        or cache_report.get("official_source_artifacts_unmodified") is not True
        or cache_report.get("scope", {}).get("eligible_reviewed_pairs")
        != len(data["eligible_rows"])
    ):
        raise GTAConnectorError("GTA feature cache report contract mismatch")
    dimension = cache_report.get("feature_dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise GTAConnectorError("GTA feature dimension is invalid")

    feature_rows = _read_jsonl(features_path, "GTA official features")
    features: dict[tuple[str, str], list[list[float]]] = collections.defaultdict(list)
    sample_ids = set()
    for row in feature_rows:
        sample_id = row.get("sample_id")
        game = row.get("game")
        component = row.get("component_id")
        vector = row.get("feature")
        if (
            not isinstance(sample_id, str)
            or sample_id in sample_ids
            or not isinstance(game, str)
            or game not in data["games"]
            or not isinstance(component, str)
            or row.get("feature_dimension") != dimension
            or row.get("l2_normalized") is not True
            or not isinstance(vector, list)
            or len(vector) != dimension
        ):
            raise GTAConnectorError("GTA feature row schema/uniqueness mismatch")
        parsed = [_finite(value, f"GTA feature {sample_id}") for value in vector]
        norm = math.sqrt(sum(value * value for value in parsed))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=2e-6):
            raise GTAConnectorError(f"GTA feature is not L2 normalized: {sample_id}")
        sample_ids.add(sample_id)
        features[(game, component)].append(parsed)
    if len(feature_rows) != cache_report.get("scope", {}).get("samples"):
        raise GTAConnectorError("GTA feature row count/report mismatch")
    expected_components = {
        (row["game"], row[side])
        for row in data["eligible_rows"]
        for side in ("left_component_id", "right_component_id")
    }
    if set(features) != expected_components or cache_report.get("scope", {}).get(
        "components"
    ) != len(expected_components):
        raise GTAConnectorError("GTA feature component scope mismatch")

    baseline_manifest_path, baseline_manifest_sha = _verify_file(
        repo_root, config.get("frozen_baseline_manifest"), "frozen baseline manifest"
    )
    baseline_manifest = _read_json(baseline_manifest_path, "frozen baseline manifest")
    baseline_report_path, baseline_report_sha = _manifest_output(
        baseline_manifest_path,
        baseline_manifest,
        "connector_baseline_evaluation.json",
        "frozen connector baseline",
    )
    baseline_report = _read_json(baseline_report_path, "frozen connector baseline report")
    if (
        baseline_report.get("test10_opened") is not False
        or baseline_report.get("production_change_allowed") is not False
        or baseline_report.get("inputs", {}).get("owner_gold_manifest", {}).get("sha256")
        != data["bindings"]["owner_gold_manifest"]["sha256"]
    ):
        raise GTAConnectorError("frozen baseline/owner Gold mismatch")

    data["bindings"].update(
        {
            "base_connector_config": {"path": str(base_path), "sha256": base_sha},
            "frozen_baseline_manifest": {
                "path": str(baseline_manifest_path),
                "sha256": baseline_manifest_sha,
            },
            "frozen_baseline_report": {
                "path": str(baseline_report_path),
                "sha256": baseline_report_sha,
            },
            "gta_feature_cache_manifest": {
                "path": str(cache_manifest_path),
                "sha256": cache_manifest_sha,
            },
            "gta_feature_cache_report": {
                "path": str(cache_report_path),
                "sha256": cache_report_sha,
            },
            "gta_official_features": {
                "path": str(features_path),
                "sha256": features_sha,
            },
        }
    )
    return config, data, feature_rows


def _official_distances(rows: list[dict], feature_rows: list[dict]) -> dict[str, float]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment contract
        raise GTAConnectorError("PyTorch is required to replay GTA cosine distance") from exc
    grouped: dict[tuple[str, str], list[list[float]]] = collections.defaultdict(list)
    for row in feature_rows:
        grouped[(row["game"], row["component_id"])].append(row["feature"])
    scores = {}
    for row in rows:
        game = row["game"]
        left = torch.tensor(
            grouped[(game, row["left_component_id"])], dtype=torch.float32
        )
        right = torch.tensor(
            grouped[(game, row["right_component_id"])], dtype=torch.float32
        )
        numerator = torch.matmul(left, right.T)
        denominator = torch.matmul(
            torch.linalg.vector_norm(left, ord=2, dim=1, keepdim=True),
            torch.linalg.vector_norm(right, ord=2, dim=1, keepdim=True).T,
        )
        cosine_distance = 1.0 - numerator / denominator
        score = float(cosine_distance.sum().item() / (len(left) * len(right)))
        if not math.isfinite(score):
            raise GTAConnectorError(f"GTA distance is invalid: {row['review_id']}")
        scores[row["review_id"]] = score
    return scores


def evaluate_gta_connector(config_path: Path, repo_root: Path) -> dict:
    config, data, feature_rows = _load_inputs(config_path, repo_root)
    rows = data["eligible_rows"]
    games = data["games"]
    hard_rows = data["hard_rows"]
    scores = _official_distances(rows, feature_rows)
    default_threshold = config["official_default_merge_distance_threshold"]
    methods = []
    predictions = []

    # Official refine_tracklets.py uses a strict `< merge_dist_thres` loop.
    default_direct = {
        row["review_id"]
        for row in rows
        if scores[row["review_id"]] < default_threshold
    }
    result, closure, violations = _method_result(
        "gta_official_sportsmot_default_pairwise",
        "official all-instance mean cosine distance with strict SportsMOT threshold <0.4",
        rows,
        games,
        hard_rows,
        default_direct,
        scores=scores,
        thresholds=default_threshold,
        extra={
            "official_default_threshold_transfer": True,
            "official_greedy_distance_recalculation_replayed": False,
            "official_spatial_constraint_replayed": False,
            "production_promotion_allowed": False,
        },
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, default_direct, closure,
            scores=scores, thresholds=default_threshold
        )
    )

    loo_scores = dict(scores)
    loo_thresholds = {}
    loo_direct = set()
    folds = []
    for game in games:
        train = [row for row in rows if row["game"] != game]
        held = [row for row in rows if row["game"] == game]
        threshold = _zero_wrong_merge_threshold(train, scores)
        loo_thresholds[game] = threshold
        held_same = {
            row["review_id"]
            for row in held
            if scores[row["review_id"]] <= threshold
        }
        loo_direct |= held_same
        folds.append(
            {
                "held_game": game,
                "held_metrics": _metrics(held, held_same),
                "threshold": threshold,
                "training_games": [value for value in games if value != game],
                "training_metrics": _metrics(
                    train,
                    {
                        row["review_id"]
                        for row in train
                        if scores[row["review_id"]] <= threshold
                    },
                ),
            }
        )
    result, loo_closure, violations = _method_result(
        "loo_gta_official_distance_pairwise",
        "leave-one-game-out zero-training-wrong-merge threshold on frozen official GTA features",
        rows,
        games,
        hard_rows,
        loo_direct,
        scores=loo_scores,
        thresholds=loo_thresholds,
        extra={
            "folds": folds,
            "game_disjoint_threshold_selection": True,
            "pretrained_feature_model_not_refit": True,
        },
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, loo_direct, loo_closure,
            scores=loo_scores, thresholds=loo_thresholds
        )
    )

    graph_same, blocked, accepted = _constraint_graph(
        rows, games, loo_scores, loo_thresholds, hard_rows
    )
    graph_closure, graph_violations = _equivalence_closure(
        rows, graph_same, hard_rows
    )
    if graph_closure != graph_same or graph_violations:
        raise GTAConnectorError("GTA constraint graph violated hard-negative invariant")
    graph_result = {
        "accepted_candidate_edges": len(accepted),
        "blocked_candidate_edges": len(blocked),
        "blocked_edges": blocked,
        "candidate_edge_metrics_before_constraints": _metrics(rows, loo_direct),
        "equivalence_closure_metrics": _metrics(rows, graph_same),
        "evaluation_protocol": (
            "LOO GTA distance edges plus spatial-hard-negative constrained union"
        ),
        "game_disjoint_threshold_selection": True,
        "hard_negative_constraint_violations_after_closure": 0,
        "metrics": _metrics(rows, graph_same),
        "method": "loo_gta_official_distance_constraint_graph",
        "per_game": {
            game: _metrics(
                [row for row in rows if row["game"] == game], graph_same
            )
            for game in games
        },
        "pretrained_feature_model_not_refit": True,
        "score_auc_different_positive": result["score_auc_different_positive"],
        "thresholds": loo_thresholds,
    }
    methods.append(graph_result)
    predictions.extend(
        _prediction_rows(
            graph_result["method"], rows, graph_same, graph_same,
            scores=loo_scores, thresholds=loo_thresholds,
            blocked={row["review_id"] for row in blocked},
        )
    )

    oracle_threshold = _zero_wrong_merge_threshold(rows, scores)
    oracle_direct = {
        row["review_id"]
        for row in rows
        if scores[row["review_id"]] <= oracle_threshold
    }
    oracle, oracle_closure, violations = _method_result(
        "development_oracle_gta_official_distance",
        "all development Gold used for threshold selection and evaluation",
        rows,
        games,
        hard_rows,
        oracle_direct,
        scores=scores,
        thresholds=oracle_threshold,
        extra={
            "development_oracle": True,
            "production_promotion_allowed": False,
            "training_evaluation_same_data": True,
        },
    )
    oracle["hard_negative_violation_examples"] = violations
    predictions.extend(
        _prediction_rows(
            oracle["method"], rows, oracle_direct, oracle_closure,
            scores=scores, thresholds=oracle_threshold, development_oracle=True
        )
    )

    # Development-selected deployable candidate: retain the existing frozen
    # high-precision visual branch, and only let GTA add an edge when the
    # pre-Gold visual LR is on its natural same side (<0) and team is not an
    # explicit opposite relation.  The GTA threshold is fit on all development
    # Gold, so this is a candidate for a future unseen test, not evaluation
    # evidence and not permission to open test10.
    rejected_team = set(data["config"]["team_reject_relations"])
    frozen_visual_threshold = data["config"]["frozen_proxy_threshold"]
    frozen_visual_branch = {
        row["review_id"]
        for row in rows
        if row["visual_different_score"] <= frozen_visual_threshold
        and row["team_relation"] not in rejected_team
    }
    gta_supplement = {
        row["review_id"]
        for row in rows
        if scores[row["review_id"]] <= oracle_threshold
        and row["visual_different_score"] < 0.0
        and row["team_relation"] not in rejected_team
    }
    cross_cue_direct = frozen_visual_branch | gta_supplement
    cross_cue, cross_cue_closure, violations = _method_result(
        "development_candidate_cross_cue_union",
        (
            "post-Gold development selection: frozen visual+team branch OR "
            "GTA-development-threshold edge with visual score <0 and team not opposite"
        ),
        rows,
        games,
        hard_rows,
        cross_cue_direct,
        thresholds={
            "frozen_visual_threshold": frozen_visual_threshold,
            "gta_development_zero_merge_threshold": oracle_threshold,
            "gta_supplement_visual_boundary": 0.0,
            "team_reject_relations": sorted(rejected_team),
        },
        extra={
            "base_branch_edges": len(frozen_visual_branch),
            "development_selected_after_error_analysis": True,
            "direct_union_edges": len(cross_cue_direct),
            "gta_supplement_edges": len(gta_supplement),
            "production_promotion_allowed": False,
            "test10_release_allowed": False,
        },
    )
    cross_cue["hard_negative_violation_examples"] = violations
    methods.append(cross_cue)
    predictions.extend(
        _prediction_rows(
            cross_cue["method"],
            rows,
            cross_cue_direct,
            cross_cue_closure,
            scores=scores,
        )
    )

    baseline_report = _read_json(
        Path(data["bindings"]["frozen_baseline_report"]["path"]),
        "frozen connector baseline report",
    )
    baseline_metrics = {
        method["method"]: method["equivalence_closure_metrics"]
        for method in baseline_report["methods"]
    }
    report = {
        "competition": "CBA",
        "development_benchmark": True,
        "development_oracle": oracle,
        "distance_definition": (
            "official refine_tracklets.py mean cosine distance over every cross-instance pair"
        ),
        "evaluation_scope": {
            **data["observed_scope"],
            "components_with_gta_features_in_eligible_pairs": len(
                {
                    (row["game"], row[side])
                    for row in rows
                    for side in ("left_component_id", "right_component_id")
                }
            ),
            "global_candidate_universe_complete": False,
        },
        "inputs": {
            **data["bindings"],
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        },
        "methods": methods,
        "official_method_limitations": [
            "SportsMOT default 0.4 is a transfer baseline, not a CBA threshold",
            (
                "review Gold scores candidate pairs; official global greedy merge/"
                "recalculation is not replayed"
            ),
            (
                "official full-track spatial_factor rule is not replayed from the "
                "six-frame review contexts"
            ),
            (
                "57 game-qualified component nodes (55 distinct ID strings because "
                "IDs are game-local) cover only eligible reviewed feature scope"
            ),
        ],
        "production_change_allowed": False,
        "promotion_assessment": {
            "best_development_candidate": cross_cue["method"],
            "best_development_candidate_metrics": cross_cue[
                "equivalence_closure_metrics"
            ],
            "development_selection_used_current_gold": True,
            "production_change_allowed": False,
            "test10_release_allowed": False,
        },
        "relative_to_existing_baselines": {
            "frozen_proxy_plus_team_reject": baseline_metrics[
                "frozen_proxy_plus_team_reject"
            ],
            "loo_multicue_lr_constraint_graph": baseline_metrics[
                "loo_multicue_lr_constraint_graph"
            ],
        },
        "schema_version": 1,
        "score_direction": "lower_distance_means_more_likely_same_identity",
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }
    curves = _threshold_curve(
        "development_oracle_gta_official_distance", rows, scores, lambda row: True
    )
    return {"curves": curves, "predictions": predictions, "report": report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _reject_test10(args.output, "GTA connector benchmark output")
        if args.output.exists():
            raise GTAConnectorError(f"output already exists: {args.output}")
        evaluated = evaluate_gta_connector(args.config.resolve(), args.repo_root.resolve())
        json.dumps(evaluated["report"], ensure_ascii=False, sort_keys=True)
        args.output.mkdir(parents=True)
        report_path = args.output / "gta_connector_evaluation.json"
        predictions_path = args.output / "pair_predictions.jsonl"
        curves_path = args.output / "development_threshold_curve.jsonl"
        _write_json(report_path, evaluated["report"])
        _write_jsonl(predictions_path, evaluated["predictions"])
        _write_jsonl(curves_path, evaluated["curves"])
        manifest = {
            "advisory_only": True,
            "global_candidate_universe_complete": False,
            "inputs": evaluated["report"]["inputs"],
            "outputs": {
                report_path.name: sha256_file(report_path),
                predictions_path.name: sha256_file(predictions_path),
                curves_path.name: sha256_file(curves_path),
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
            "unseen_claim": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        methods = {row["method"]: row for row in evaluated["report"]["methods"]}
        loo = methods["loo_gta_official_distance_constraint_graph"]["metrics"]
        auc = methods["loo_gta_official_distance_pairwise"][
            "score_auc_different_positive"
        ]
        print(
            "GTA connector benchmark: "
            f"auc={auc:.6f} "
            f"loo_graph_wrong_merge={loo['wrong_merge']} "
            f"same_connected={loo['same_pairs_connected']}/{loo['same_pairs']} "
            "production_change_allowed=false",
            flush=True,
        )
        return 0
    except (
        ConnectorBenchmarkError,
        GTAConnectorError,
        ReadinessError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"GTA connector benchmark failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
