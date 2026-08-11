"""Evaluate connector baselines on checksum-bound owner cross-track Gold.

The benchmark is deliberately development-only.  It compares the pre-Gold
frozen handcrafted visual score, a team reject option, leave-one-game-out
thresholding, a multi-cue logistic regression, a hard-negative constrained
identity graph, and a simple structural rule.  Test10 is never read.

Pairwise scores and identity-equivalence closure are reported separately.  A
set of individually plausible edges can create additional wrong merges after
transitive closure, so production safety is never inferred from pairwise
precision alone.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Callable

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    _verify_file,
    _write_json,
    sha256_file,
)


DEFAULT_CONFIG = Path(__file__).with_name(
    "owner_cross_track_connector_benchmark_config.json"
)
SAME = "same_identity"
DIFFERENT = "different_identity"
SPATIAL_HARD_NEGATIVE = "spatial_same_frame_logic_from_component_gold"


class ConnectorBenchmarkError(ReadinessError):
    """A connector benchmark input or evaluation contract is invalid."""


def _finite_number(value: object, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConnectorBenchmarkError(f"{description} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ConnectorBenchmarkError(f"{description} must be finite")
    return result


def _manifest_output(
    manifest_path: Path,
    manifest: dict,
    name: str,
    description: str,
) -> tuple[Path, str]:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ConnectorBenchmarkError(f"{description} manifest has no outputs")
    expected = outputs.get(name)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ConnectorBenchmarkError(f"{description} does not bind {name}")
    path = (manifest_path.parent / name).resolve()
    _reject_test10(path, description)
    if not path.is_file() or sha256_file(path) != expected:
        raise ConnectorBenchmarkError(f"{description} output mismatch: {path}")
    return path, expected


def _canonical_pair(row: dict) -> tuple[str, str, str]:
    game = row.get("game")
    left = row.get("left_component_id")
    right = row.get("right_component_id")
    if not all(isinstance(value, str) and value for value in (game, left, right)):
        raise ConnectorBenchmarkError("connector row lacks game/component keys")
    if left == right:
        raise ConnectorBenchmarkError(f"self connector pair is invalid: {game}/{left}")
    first, second = sorted((left, right))
    return game, first, second


def _validate_proxy_model(report: dict, visual_features: list[str]) -> dict:
    config = report.get("config")
    model = report.get("model")
    tune = report.get("tune")
    if not isinstance(config, dict) or config.get("features") != visual_features:
        raise ConnectorBenchmarkError("frozen proxy feature order mismatch")
    if not isinstance(model, dict) or not isinstance(tune, dict):
        raise ConnectorBenchmarkError("frozen proxy report lacks model/tune")
    result = {
        "coef": model.get("coef"),
        "intercept": model.get("intercept"),
        "mu": model.get("mu"),
        "sd": model.get("sd"),
        "threshold": tune.get("threshold"),
    }
    size = len(visual_features)
    for key in ("coef", "mu", "sd"):
        values = result[key]
        if not isinstance(values, list) or len(values) != size:
            raise ConnectorBenchmarkError(f"frozen proxy {key} shape mismatch")
        result[key] = [
            _finite_number(value, f"frozen proxy {key}") for value in values
        ]
    result["intercept"] = _finite_number(
        result["intercept"], "frozen proxy intercept"
    )
    result["threshold"] = _finite_number(
        result["threshold"], "frozen proxy tune threshold"
    )
    if any(value <= 0 for value in result["sd"]):
        raise ConnectorBenchmarkError("frozen proxy standard deviations must be positive")
    return result


def _proxy_score(row: dict, features: list[str], model: dict) -> float:
    distances = row.get("visual_distances")
    if not isinstance(distances, dict):
        raise ConnectorBenchmarkError("candidate lacks visual_distances")
    values = [
        _finite_number(distances.get(name), f"candidate {name}") for name in features
    ]
    return float(
        model["intercept"]
        + sum(
            coefficient * (value - mean) / sd
            for value, coefficient, mean, sd in zip(
                values, model["coef"], model["mu"], model["sd"]
            )
        )
    )


def _validate_candidate_row(
    row: dict,
    games: set[str],
    visual_features: list[str],
    proxy_model: dict,
) -> None:
    review_id = row.get("review_id")
    if not isinstance(review_id, str) or not review_id:
        raise ConnectorBenchmarkError("candidate lacks review_id")
    game, _, _ = _canonical_pair(row)
    if game not in games:
        raise ConnectorBenchmarkError(f"candidate game is outside configured scope: {game}")
    if row.get("team_relation") not in {"same", "opposite", "unknown"}:
        raise ConnectorBenchmarkError(f"candidate has invalid team relation: {review_id}")
    if not isinstance(row.get("same_shot_transition"), bool):
        raise ConnectorBenchmarkError(f"candidate lacks same_shot_transition: {review_id}")
    gap = row.get("temporal_gap_frames")
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ConnectorBenchmarkError(f"candidate has invalid temporal gap: {review_id}")
    _finite_number(
        row.get("endpoint_distance_body_heights"),
        f"candidate endpoint distance {review_id}",
    )
    recorded_score = _finite_number(
        row.get("visual_different_score"), f"candidate visual score {review_id}"
    )
    replayed_score = _proxy_score(row, visual_features, proxy_model)
    if not math.isclose(recorded_score, replayed_score, rel_tol=0.0, abs_tol=1e-10):
        raise ConnectorBenchmarkError(
            f"candidate visual score cannot be replayed from frozen model: {review_id}"
        )


def _load_court_pair_diagnostics(
    config: dict,
    repo_root: Path,
    owner_gold_manifest_sha: str,
    eligible_rows: list[dict],
) -> tuple[dict[str, dict], dict | None, dict | None]:
    binding = config.get("court_pair_diagnostics_manifest")
    policy = config.get("court_soft_feature_policy")
    if binding is None and policy is None:
        return {}, None, None
    if not isinstance(binding, dict) or not isinstance(policy, dict):
        raise ConnectorBenchmarkError(
            "court diagnostics binding and soft-feature policy must be provided together"
        )
    if policy.get("feature_names") != [
        "log1p_clipped_court_required_speed_mps",
        "court_available",
    ]:
        raise ConnectorBenchmarkError("court soft-feature order mismatch")
    clip = _finite_number(policy.get("maximum_speed_clip_mps"), "court speed clip")
    if clip <= 0 or policy.get("missing_value_policy") != (
        "training_fold_available_log_speed_median_plus_availability_indicator"
    ):
        raise ConnectorBenchmarkError("court soft-feature policy is invalid")

    manifest_path, manifest_sha = _verify_file(
        repo_root, binding, "court pair diagnostics manifest"
    )
    manifest = _read_json(manifest_path, "court pair diagnostics manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("advisory_only") is not True
        or manifest.get("test10_opened") is not False
        or manifest.get("training_allowed") is not False
        or manifest.get("production_change_allowed") is not False
    ):
        raise ConnectorBenchmarkError("court pair diagnostics safety flags mismatch")
    bound_gold = manifest.get("inputs", {}).get("owner_gold_manifest")
    _, bound_gold_sha = _verify_file(
        repo_root, bound_gold, "court diagnostics bound owner Gold"
    )
    if bound_gold_sha != owner_gold_manifest_sha:
        raise ConnectorBenchmarkError("court diagnostics bind different owner Gold")
    diagnostics_path, diagnostics_sha = _manifest_output(
        manifest_path,
        manifest,
        "court_pair_diagnostics.jsonl",
        "court pair diagnostics",
    )

    eligible_by_id = {row["review_id"]: row for row in eligible_rows}
    by_id: dict[str, dict] = {}
    for row in _read_jsonl(diagnostics_path, "court pair diagnostics"):
        review_id = row.get("review_id")
        if not isinstance(review_id, str) or review_id in by_id:
            raise ConnectorBenchmarkError("court diagnostics have invalid review_id set")
        candidate = eligible_by_id.get(review_id)
        if candidate is None:
            raise ConnectorBenchmarkError(
                f"court diagnostic is outside eligible Gold: {review_id}"
            )
        if row.get("game") != candidate["game"] or row.get("label") != candidate["label"]:
            raise ConnectorBenchmarkError(
                f"court diagnostic candidate/Gold mismatch: {review_id}"
            )
        speed = _finite_number(row.get("speed_mps"), f"court speed {review_id}")
        if speed < 0:
            raise ConnectorBenchmarkError(f"court speed must be nonnegative: {review_id}")
        by_id[review_id] = {"speed_mps": speed}
    if not by_id:
        raise ConnectorBenchmarkError("court diagnostics contain no usable pair")
    return (
        by_id,
        {"maximum_speed_clip_mps": clip, **policy},
        {
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "court_pair_diagnostics.jsonl": {
                "path": str(diagnostics_path),
                "sha256": diagnostics_sha,
            },
        },
    )


def _load_dataset(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "connector benchmark config")
    config = _read_json(config_path, "connector benchmark config")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or config.get("test10_opened") is not False
    ):
        raise ConnectorBenchmarkError(
            "connector config must be schema v1 CBA with test10_opened=false"
        )
    games_value = config.get("development_games")
    if (
        not isinstance(games_value, list)
        or len(games_value) < 3
        or len(set(games_value)) != len(games_value)
        or not all(isinstance(game, str) and game for game in games_value)
    ):
        raise ConnectorBenchmarkError("development_games must contain >=3 unique games")
    for game in games_value:
        _reject_test10(game, "development game")
    games = set(games_value)

    visual_features = config.get("visual_features")
    multicue_features = config.get("multicue_features")
    if (
        not isinstance(visual_features, list)
        or not visual_features
        or len(set(visual_features)) != len(visual_features)
        or not all(isinstance(name, str) and name for name in visual_features)
    ):
        raise ConnectorBenchmarkError("visual_features are invalid")
    if (
        not isinstance(multicue_features, list)
        or multicue_features[: len(visual_features)] != visual_features
        or len(set(multicue_features)) != len(multicue_features)
    ):
        raise ConnectorBenchmarkError("multicue feature order is invalid")
    if config.get("threshold_rule") != (
        "predict_same_below_nextafter_minimum_training_different_score"
    ):
        raise ConnectorBenchmarkError("zero-wrong-merge threshold rule mismatch")

    source_path, source_sha = _verify_file(
        repo_root, config.get("source_candidate_manifest"), "source candidate manifest"
    )
    source_manifest = _read_json(source_path, "source candidate manifest")
    if (
        source_manifest.get("schema_version") != 1
        or source_manifest.get("candidate_only") is not True
        or source_manifest.get("test10_opened") is not False
        or source_manifest.get("global_candidate_universe_complete") is not False
    ):
        raise ConnectorBenchmarkError("source candidate manifest safety flags mismatch")
    private_path, private_sha = _manifest_output(
        source_path, source_manifest, "private_manifest.jsonl", "source candidates"
    )

    gold_path, gold_sha = _verify_file(
        repo_root, config.get("owner_gold_manifest"), "owner Gold manifest"
    )
    gold_manifest = _read_json(gold_path, "owner Gold manifest")
    if (
        gold_manifest.get("schema_version") != 1
        or gold_manifest.get("competition") != "CBA"
        or gold_manifest.get("review_tier") != "owner_single_review"
        or gold_manifest.get("independent_dual_review") is not False
        or gold_manifest.get("development_gold_eligible") is not True
        or gold_manifest.get("evaluation_allowed") is not True
        or gold_manifest.get("global_candidate_universe_complete") is not False
        or gold_manifest.get("test10_opened") is not False
        or gold_manifest.get("production_change_allowed") is not False
        or gold_manifest.get("training_allowed") is not False
    ):
        raise ConnectorBenchmarkError("owner Gold manifest contract mismatch")
    bound_source = gold_manifest.get("inputs", {}).get("source_manifest")
    bound_source_path, bound_source_sha = _verify_file(
        repo_root, bound_source, "owner Gold bound source manifest"
    )
    if bound_source_sha != source_sha or bound_source_path != source_path:
        raise ConnectorBenchmarkError("owner Gold does not bind source candidates")
    reviewed_path, reviewed_sha = _manifest_output(
        gold_path, gold_manifest, "reviewed_relations.jsonl", "owner Gold"
    )
    connector_path, connector_sha = _manifest_output(
        gold_path, gold_manifest, "connector_gold_pairs.jsonl", "owner Gold"
    )

    proxy_path, proxy_sha = _verify_file(
        repo_root, config.get("frozen_proxy_report"), "frozen proxy report"
    )
    proxy_report = _read_json(proxy_path, "frozen proxy report")
    proxy_model = _validate_proxy_model(proxy_report, visual_features)
    expected_threshold = _finite_number(
        config.get("frozen_proxy_threshold"), "configured frozen threshold"
    )
    if proxy_model["threshold"] != expected_threshold:
        raise ConnectorBenchmarkError("configured and frozen proxy thresholds disagree")

    private_rows = _read_jsonl(private_path, "source candidate private rows")
    private_by_id: dict[str, dict] = {}
    for row in private_rows:
        _validate_candidate_row(row, games, visual_features, proxy_model)
        review_id = row["review_id"]
        if review_id in private_by_id:
            raise ConnectorBenchmarkError(f"duplicate candidate review_id: {review_id}")
        private_by_id[review_id] = row

    reviewed_rows = _read_jsonl(reviewed_path, "owner reviewed relations")
    if len(reviewed_rows) != len(private_rows):
        raise ConnectorBenchmarkError("reviewed relation/candidate count mismatch")
    eligible_rows = []
    seen_review_ids = set()
    for relation in reviewed_rows:
        review_id = relation.get("review_id")
        if not isinstance(review_id, str) or review_id in seen_review_ids:
            raise ConnectorBenchmarkError("reviewed relations have invalid review_id set")
        seen_review_ids.add(review_id)
        candidate = private_by_id.get(review_id)
        if candidate is None:
            raise ConnectorBenchmarkError(f"reviewed relation has no candidate: {review_id}")
        for key in ("game", "left_component_id", "right_component_id"):
            if relation.get(key) != candidate.get(key):
                raise ConnectorBenchmarkError(
                    f"reviewed relation/candidate {key} mismatch: {review_id}"
                )
        if relation.get("review_tier") != "owner_single_review":
            raise ConnectorBenchmarkError(f"invalid relation review tier: {review_id}")
        eligible = relation.get("evaluation_eligible")
        label = relation.get("label")
        if eligible is True:
            if label not in {SAME, DIFFERENT} or relation.get("exclusion_reason") is not None:
                raise ConnectorBenchmarkError(f"invalid eligible relation: {review_id}")
            eligible_rows.append({**candidate, **relation})
        elif eligible is False:
            if not isinstance(relation.get("exclusion_reason"), str):
                raise ConnectorBenchmarkError(f"excluded relation lacks reason: {review_id}")
        else:
            raise ConnectorBenchmarkError(f"relation eligibility is invalid: {review_id}")
    if seen_review_ids != set(private_by_id):
        raise ConnectorBenchmarkError("reviewed relation universe is incomplete")

    connector_rows = _read_jsonl(connector_path, "connector Gold ledger")
    explicit_rows = [
        row
        for row in connector_rows
        if row.get("gold_source") == "explicit_owner_single_review"
    ]
    hard_rows = [
        row for row in connector_rows if row.get("gold_source") == SPATIAL_HARD_NEGATIVE
    ]
    if len(explicit_rows) + len(hard_rows) != len(connector_rows):
        raise ConnectorBenchmarkError("connector Gold has an unknown gold_source")
    explicit_signature = {
        (row.get("review_id"), row.get("label"), _canonical_pair(row))
        for row in explicit_rows
    }
    eligible_signature = {
        (row["review_id"], row["label"], _canonical_pair(row)) for row in eligible_rows
    }
    if explicit_signature != eligible_signature:
        raise ConnectorBenchmarkError("connector Gold explicit rows mismatch reviewed Gold")
    hard_keys = set()
    for row in hard_rows:
        if (
            row.get("label") != DIFFERENT
            or row.get("evaluation_eligible") is not True
            or row.get("evaluation_allowed") is not True
            or row.get("training_allowed") is not False
        ):
            raise ConnectorBenchmarkError("spatial hard-negative contract mismatch")
        key = _canonical_pair(row)
        if key in hard_keys:
            raise ConnectorBenchmarkError(f"duplicate hard negative: {key}")
        hard_keys.add(key)

    expected = config.get("expected_scope")
    summary = gold_manifest.get("summary")
    source_summary = source_manifest.get("summary")
    if not all(isinstance(value, dict) for value in (expected, summary, source_summary)):
        raise ConnectorBenchmarkError("benchmark expected/manifest summaries are missing")
    source_games = source_summary.get("games")
    if not isinstance(source_games, dict) or set(source_games) != games:
        raise ConnectorBenchmarkError("source candidate game scope mismatch")
    observed_scope = {
        "candidate_pairs": len(private_rows),
        "components": sum(int(value.get("components", -1)) for value in source_games.values()),
        "components_with_feature_evidence": sum(
            int(value.get("components_with_feature_evidence", -1))
            for value in source_games.values()
        ),
        "eligible_different_pairs": sum(
            row["label"] == DIFFERENT for row in eligible_rows
        ),
        "eligible_same_pairs": sum(row["label"] == SAME for row in eligible_rows),
        "excluded_reviewed_pairs": len(reviewed_rows) - len(eligible_rows),
        "spatial_hard_negative_pairs": len(hard_rows),
    }
    if observed_scope != expected:
        raise ConnectorBenchmarkError(
            f"observed benchmark scope differs from frozen config: {observed_scope}"
        )
    if (
        source_manifest.get("review_cases") != observed_scope["candidate_pairs"]
        or summary.get("owner_reviewed_pairs") != observed_scope["candidate_pairs"]
        or summary.get("excluded_owner_reviewed_pairs")
        != observed_scope["excluded_reviewed_pairs"]
        or summary.get("derived_spatial_same_frame_different_pairs")
        != observed_scope["spatial_hard_negative_pairs"]
    ):
        raise ConnectorBenchmarkError("manifest summary disagrees with frozen scope")

    court_by_id, court_policy, court_bindings = _load_court_pair_diagnostics(
        config, repo_root, gold_sha, eligible_rows
    )

    bindings = {
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "frozen_proxy_report": {"path": str(proxy_path), "sha256": proxy_sha},
        "owner_gold_manifest": {"path": str(gold_path), "sha256": gold_sha},
        "owner_gold_reviewed_relations": {
            "path": str(reviewed_path),
            "sha256": reviewed_sha,
        },
        "owner_gold_connector_pairs": {
            "path": str(connector_path),
            "sha256": connector_sha,
        },
        "source_candidate_manifest": {
            "path": str(source_path),
            "sha256": source_sha,
        },
        "source_candidate_private_rows": {
            "path": str(private_path),
            "sha256": private_sha,
        },
    }
    if court_bindings is not None:
        bindings["court_pair_diagnostics"] = court_bindings
    return {
        "config": config,
        "config_path": config_path,
        "court_by_id": court_by_id,
        "court_policy": court_policy,
        "eligible_rows": eligible_rows,
        "games": games_value,
        "hard_rows": hard_rows,
        "observed_scope": observed_scope,
        "proxy_model": proxy_model,
        "bindings": bindings,
    }


def _metrics(rows: list[dict], predicted_same: set[str]) -> dict:
    true_same = sum(row["label"] == SAME for row in rows)
    true_different = len(rows) - true_same
    same_correct = sum(
        row["label"] == SAME and row["review_id"] in predicted_same for row in rows
    )
    wrong_merge = sum(
        row["label"] == DIFFERENT and row["review_id"] in predicted_same
        for row in rows
    )
    predicted_count = same_correct + wrong_merge
    wrong_split = true_same - same_correct
    return {
        "evaluated_pairs": len(rows),
        "predicted_same_pairs": predicted_count,
        "predicted_same_precision": (
            same_correct / predicted_count if predicted_count else None
        ),
        "same_pairs": true_same,
        "same_pairs_connected": same_correct,
        "same_recall": same_correct / true_same if true_same else None,
        "different_pairs": true_different,
        "wrong_merge": wrong_merge,
        "wrong_split": wrong_split,
    }


def _per_game_metrics(
    rows: list[dict], games: list[str], predicted_same: set[str]
) -> dict:
    return {
        game: _metrics(
            [row for row in rows if row["game"] == game], predicted_same
        )
        for game in games
    }


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, value: tuple[str, str]) -> tuple[str, str]:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: tuple[str, str], right: tuple[str, str]) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            first, second = sorted((left_root, right_root))
            self.parent[second] = first


def _equivalence_closure(
    rows: list[dict], direct_same: set[str], hard_rows: list[dict]
) -> tuple[set[str], list[dict]]:
    union = _UnionFind()
    for row in rows:
        if row["review_id"] in direct_same:
            game = row["game"]
            union.union(
                (game, row["left_component_id"]),
                (game, row["right_component_id"]),
            )
    closure = {
        row["review_id"]
        for row in rows
        if union.find((row["game"], row["left_component_id"]))
        == union.find((row["game"], row["right_component_id"]))
    }
    violations = []
    for row in hard_rows:
        game = row["game"]
        if union.find((game, row["left_component_id"])) == union.find(
            (game, row["right_component_id"])
        ):
            violations.append(
                {
                    "game": game,
                    "left_component_id": row["left_component_id"],
                    "right_component_id": row["right_component_id"],
                }
            )
    return closure, violations


def _auc_different(rows: list[dict], scores: dict[str, float]) -> float | None:
    different = [scores[row["review_id"]] for row in rows if row["label"] == DIFFERENT]
    same = [scores[row["review_id"]] for row in rows if row["label"] == SAME]
    if not different or not same:
        return None
    wins = 0.0
    for positive in different:
        for negative in same:
            wins += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return wins / (len(different) * len(same))


def _zero_wrong_merge_threshold(rows: list[dict], scores: dict[str, float]) -> float:
    different_scores = [
        scores[row["review_id"]] for row in rows if row["label"] == DIFFERENT
    ]
    if not different_scores:
        raise ConnectorBenchmarkError("zero-wrong-merge threshold needs different Gold")
    return math.nextafter(min(different_scores), -math.inf)


def _method_result(
    name: str,
    protocol: str,
    rows: list[dict],
    games: list[str],
    hard_rows: list[dict],
    direct_same: set[str],
    *,
    scores: dict[str, float] | None = None,
    thresholds: object = None,
    extra: dict | None = None,
) -> tuple[dict, set[str], list[dict]]:
    closure, violations = _equivalence_closure(rows, direct_same, hard_rows)
    result = {
        "equivalence_closure_metrics": _metrics(rows, closure),
        "evaluation_protocol": protocol,
        "hard_negative_constraint_violations_after_closure": len(violations),
        "metrics": _metrics(rows, direct_same),
        "method": name,
        "per_game": _per_game_metrics(rows, games, direct_same),
        "score_auc_different_positive": (
            _auc_different(rows, scores) if scores is not None else None
        ),
        "thresholds": thresholds,
    }
    if extra:
        result.update(extra)
    return result, closure, violations


def _multicue_vector(row: dict, names: list[str]) -> list[float]:
    distances = row["visual_distances"]
    derived = {
        "log1p_temporal_gap_frames": math.log1p(row["temporal_gap_frames"]),
        "endpoint_distance_body_heights": _finite_number(
            row["endpoint_distance_body_heights"], "endpoint distance"
        ),
        "same_shot_transition": float(row["same_shot_transition"]),
        "team_relation_same": float(row["team_relation"] == "same"),
        "team_relation_opposite": float(row["team_relation"] == "opposite"),
    }
    values = []
    for name in names:
        if name in distances:
            values.append(_finite_number(distances[name], name))
        elif name in derived:
            values.append(float(derived[name]))
        else:
            raise ConnectorBenchmarkError(f"unsupported multicue feature: {name}")
    return values


def _fit_multicue_lr(
    train_rows: list[dict], score_rows: list[dict], config: dict
) -> tuple[dict[str, float], dict[str, float], dict]:
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover - environment contract
        raise ConnectorBenchmarkError(
            "numpy and scikit-learn are required for the multi-cue baseline"
        ) from exc

    feature_names = config["multicue_features"]
    parameters = config.get("multicue_logistic_regression")
    if not isinstance(parameters, dict):
        raise ConnectorBenchmarkError("multicue_logistic_regression config is missing")
    train_x = np.asarray(
        [_multicue_vector(row, feature_names) for row in train_rows], dtype=float
    )
    train_y = np.asarray(
        [int(row["label"] == DIFFERENT) for row in train_rows], dtype=int
    )
    if set(train_y.tolist()) != {0, 1}:
        raise ConnectorBenchmarkError("each LR training split must contain both labels")
    mean = train_x.mean(axis=0)
    raw_sd = train_x.std(axis=0)
    sd = np.where(raw_sd < 1e-12, 1.0, raw_sd)
    model = LogisticRegression(
        C=_finite_number(parameters.get("C"), "LR C"),
        max_iter=int(parameters.get("max_iter")),
        random_state=int(parameters.get("random_state")),
        solver=str(parameters.get("solver")),
        tol=_finite_number(parameters.get("tol"), "LR tol"),
    ).fit((train_x - mean) / sd, train_y)

    def score(selected: list[dict]) -> dict[str, float]:
        values = np.asarray(
            [_multicue_vector(row, feature_names) for row in selected], dtype=float
        )
        decision = model.decision_function((values - mean) / sd)
        return {
            row["review_id"]: float(value)
            for row, value in zip(selected, decision.tolist())
        }

    provenance = {
        "coef": [float(value) for value in model.coef_[0].tolist()],
        "feature_names": feature_names,
        "intercept": float(model.intercept_[0]),
        "mean": [float(value) for value in mean.tolist()],
        "n_iter": int(model.n_iter_[0]),
        "sd": [float(value) for value in sd.tolist()],
        "zero_variance_features": [
            feature_names[index]
            for index, value in enumerate(raw_sd.tolist())
            if value < 1e-12
        ],
    }
    return score(train_rows), score(score_rows), provenance


def _fit_multicue_lr_with_court(
    train_rows: list[dict],
    score_rows: list[dict],
    config: dict,
    court_by_id: dict[str, dict],
    court_policy: dict,
) -> tuple[dict[str, float], dict[str, float], dict]:
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover - environment contract
        raise ConnectorBenchmarkError(
            "numpy and scikit-learn are required for the court multi-cue baseline"
        ) from exc

    base_names = config["multicue_features"]
    feature_names = base_names + court_policy["feature_names"]
    clip = court_policy["maximum_speed_clip_mps"]
    available_train = [
        math.log1p(min(court_by_id[row["review_id"]]["speed_mps"], clip))
        for row in train_rows
        if row["review_id"] in court_by_id
    ]
    if not available_train:
        raise ConnectorBenchmarkError(
            "each court LR training fold needs at least one available court pair"
        )
    missing_fill = float(np.median(np.asarray(available_train, dtype=float)))

    def vector(row: dict) -> list[float]:
        court = court_by_id.get(row["review_id"])
        if court is None:
            court_values = [missing_fill, 0.0]
        else:
            court_values = [
                math.log1p(min(court["speed_mps"], clip)),
                1.0,
            ]
        return _multicue_vector(row, base_names) + court_values

    parameters = config["multicue_logistic_regression"]
    train_x = np.asarray([vector(row) for row in train_rows], dtype=float)
    train_y = np.asarray(
        [int(row["label"] == DIFFERENT) for row in train_rows], dtype=int
    )
    if set(train_y.tolist()) != {0, 1}:
        raise ConnectorBenchmarkError("each court LR training split must contain both labels")
    mean = train_x.mean(axis=0)
    raw_sd = train_x.std(axis=0)
    sd = np.where(raw_sd < 1e-12, 1.0, raw_sd)
    model = LogisticRegression(
        C=_finite_number(parameters.get("C"), "LR C"),
        max_iter=int(parameters.get("max_iter")),
        random_state=int(parameters.get("random_state")),
        solver=str(parameters.get("solver")),
        tol=_finite_number(parameters.get("tol"), "LR tol"),
    ).fit((train_x - mean) / sd, train_y)

    def score(selected: list[dict]) -> dict[str, float]:
        values = np.asarray([vector(row) for row in selected], dtype=float)
        decision = model.decision_function((values - mean) / sd)
        return {
            row["review_id"]: float(value)
            for row, value in zip(selected, decision.tolist())
        }

    provenance = {
        "coef": [float(value) for value in model.coef_[0].tolist()],
        "court_available_training_pairs": len(available_train),
        "court_missing_fill_log_speed": missing_fill,
        "feature_names": feature_names,
        "intercept": float(model.intercept_[0]),
        "mean": [float(value) for value in mean.tolist()],
        "n_iter": int(model.n_iter_[0]),
        "sd": [float(value) for value in sd.tolist()],
        "zero_variance_features": [
            feature_names[index]
            for index, value in enumerate(raw_sd.tolist())
            if value < 1e-12
        ],
    }
    return score(train_rows), score(score_rows), provenance


def _constraint_graph(
    rows: list[dict],
    games: list[str],
    scores: dict[str, float],
    thresholds: dict[str, float],
    hard_rows: list[dict],
) -> tuple[set[str], list[dict], set[str]]:
    predicted_same: set[str] = set()
    accepted_edges: set[str] = set()
    blocked = []
    for game in games:
        game_rows = [row for row in rows if row["game"] == game]
        candidates = sorted(
            (
                row
                for row in game_rows
                if scores[row["review_id"]] <= thresholds[game]
            ),
            key=lambda row: (scores[row["review_id"]], row["review_id"]),
        )
        constraints = {
            frozenset((row["left_component_id"], row["right_component_id"]))
            for row in hard_rows
            if row["game"] == game
        }
        parent: dict[str, str] = {}
        members: dict[str, set[str]] = {}

        def find(value: str) -> str:
            parent.setdefault(value, value)
            members.setdefault(value, {value})
            if parent[value] != value:
                parent[value] = find(parent[value])
            return parent[value]

        for row in candidates:
            left_root = find(row["left_component_id"])
            right_root = find(row["right_component_id"])
            if left_root == right_root:
                accepted_edges.add(row["review_id"])
                continue
            crossing = sorted(
                sorted(pair)
                for pair in constraints
                if any(
                    first in members[left_root] and second in members[right_root]
                    or first in members[right_root] and second in members[left_root]
                    for first, second in [tuple(pair)]
                )
            )
            if crossing:
                blocked.append(
                    {
                        "blocking_hard_negative_pairs": crossing,
                        "game": game,
                        "review_id": row["review_id"],
                        "score": scores[row["review_id"]],
                    }
                )
                continue
            first_root, second_root = sorted((left_root, right_root))
            parent[second_root] = first_root
            members[first_root] |= members[second_root]
            del members[second_root]
            accepted_edges.add(row["review_id"])

        for row in game_rows:
            if find(row["left_component_id"]) == find(row["right_component_id"]):
                predicted_same.add(row["review_id"])
    return predicted_same, blocked, accepted_edges


def _prediction_rows(
    method: str,
    rows: list[dict],
    direct_same: set[str],
    closure_same: set[str],
    *,
    scores: dict[str, float] | None = None,
    thresholds: float | dict[str, float] | None = None,
    blocked: set[str] | None = None,
    development_oracle: bool = False,
) -> list[dict]:
    result = []
    for row in rows:
        threshold = thresholds
        if isinstance(thresholds, dict):
            threshold = thresholds[row["game"]]
        result.append(
            {
                "blocked_by_constraint_graph": (
                    row["review_id"] in blocked if blocked is not None else False
                ),
                "development_oracle": development_oracle,
                "direct_pair_predicted_same": row["review_id"] in direct_same,
                "equivalence_closure_predicted_same": row["review_id"] in closure_same,
                "game": row["game"],
                "gold_label": row["label"],
                "method": method,
                "review_id": row["review_id"],
                "score": scores.get(row["review_id"]) if scores is not None else None,
                "threshold": threshold,
            }
        )
    return result


def _threshold_curve(
    method: str,
    rows: list[dict],
    scores: dict[str, float],
    eligible: Callable[[dict], bool],
) -> list[dict]:
    thresholds: list[float | None] = [None] + sorted(
        {scores[row["review_id"]] for row in rows if eligible(row)}
    )
    points = []
    for threshold in thresholds:
        predicted = {
            row["review_id"]
            for row in rows
            if threshold is not None
            and eligible(row)
            and scores[row["review_id"]] <= threshold
        }
        point = {
            "method": method,
            "threshold": threshold,
            **_metrics(rows, predicted),
        }
        points.append(point)
    for point in points:
        point["pareto_optimal"] = not any(
            other["wrong_merge"] <= point["wrong_merge"]
            and other["wrong_split"] <= point["wrong_split"]
            and (
                other["wrong_merge"] < point["wrong_merge"]
                or other["wrong_split"] < point["wrong_split"]
            )
            for other in points
        )
    return points


def evaluate_connector_baselines(config_path: Path, repo_root: Path) -> dict:
    data = _load_dataset(config_path, repo_root)
    config = data["config"]
    rows = data["eligible_rows"]
    games = data["games"]
    hard_rows = data["hard_rows"]
    frozen_threshold = config["frozen_proxy_threshold"]
    frozen_scores = {
        row["review_id"]: float(row["visual_different_score"]) for row in rows
    }
    methods = []
    predictions = []

    frozen_direct = {
        row["review_id"]
        for row in rows
        if frozen_scores[row["review_id"]] <= frozen_threshold
    }
    result, closure, violations = _method_result(
        "frozen_proxy_threshold_only",
        "pre_cross_track_gold_frozen_threshold; same-game temporal-proxy model overlap",
        rows,
        games,
        hard_rows,
        frozen_direct,
        scores=frozen_scores,
        thresholds=frozen_threshold,
        extra={
            "cross_track_label_leakage": False,
            "pre_gold_frozen": True,
            "same_game_proxy_training_overlap": True,
        },
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, frozen_direct, closure,
            scores=frozen_scores, thresholds=frozen_threshold
        )
    )

    rejected_relations = set(config.get("team_reject_relations", []))
    if not rejected_relations or not rejected_relations <= {"opposite", "same", "unknown"}:
        raise ConnectorBenchmarkError("team_reject_relations are invalid")
    frozen_team_direct = {
        row["review_id"]
        for row in rows
        if frozen_scores[row["review_id"]] <= frozen_threshold
        and row["team_relation"] not in rejected_relations
    }
    result, closure, violations = _method_result(
        "frozen_proxy_plus_team_reject",
        "pre-cross-track-Gold frozen score/threshold plus post-review team hard-reject ablation",
        rows,
        games,
        hard_rows,
        frozen_team_direct,
        scores=frozen_scores,
        thresholds=frozen_threshold,
        extra={
            "cross_track_label_leakage_in_visual_score": False,
            "cross_track_labels_used_to_assess_team_reject_policy": True,
            "pre_gold_frozen": False,
            "pre_gold_frozen_score_and_threshold": True,
            "rejected_team_relations": sorted(rejected_relations),
            "same_game_proxy_training_overlap": True,
            "true_same_pairs_rejected_by_team_relation_before_score": sum(
                row["label"] == SAME and row["team_relation"] in rejected_relations
                for row in rows
            ),
        },
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, frozen_team_direct, closure,
            scores=frozen_scores, thresholds=frozen_threshold
        )
    )

    loo_frozen_scores = dict(frozen_scores)
    loo_frozen_thresholds = {}
    loo_frozen_direct = set()
    loo_frozen_folds = []
    for game in games:
        train = [row for row in rows if row["game"] != game]
        held = [row for row in rows if row["game"] == game]
        threshold = _zero_wrong_merge_threshold(train, frozen_scores)
        loo_frozen_thresholds[game] = threshold
        held_same = {
            row["review_id"]
            for row in held
            if frozen_scores[row["review_id"]] <= threshold
        }
        loo_frozen_direct |= held_same
        loo_frozen_folds.append(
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
                        if frozen_scores[row["review_id"]] <= threshold
                    },
                ),
            }
        )
    result, closure, violations = _method_result(
        "loo_frozen_zero_merge_threshold",
        "leave-one-game-out threshold only; frozen proxy model itself is not refit per fold",
        rows,
        games,
        hard_rows,
        loo_frozen_direct,
        scores=loo_frozen_scores,
        thresholds=loo_frozen_thresholds,
        extra={
            "folds": loo_frozen_folds,
            "game_disjoint_feature_model": False,
            "game_disjoint_threshold_selection": True,
        },
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, loo_frozen_direct, closure,
            scores=loo_frozen_scores, thresholds=loo_frozen_thresholds
        )
    )

    lr_scores: dict[str, float] = {}
    lr_thresholds = {}
    lr_direct = set()
    lr_folds = []
    for game in games:
        train = [row for row in rows if row["game"] != game]
        held = [row for row in rows if row["game"] == game]
        train_scores, held_scores, provenance = _fit_multicue_lr(train, held, config)
        threshold = _zero_wrong_merge_threshold(train, train_scores)
        lr_thresholds[game] = threshold
        lr_scores.update(held_scores)
        held_same = {
            row["review_id"]
            for row in held
            if held_scores[row["review_id"]] <= threshold
        }
        lr_direct |= held_same
        lr_folds.append(
            {
                "held_game": game,
                "held_metrics": _metrics(held, held_same),
                "model": provenance,
                "threshold": threshold,
                "training_games": [value for value in games if value != game],
                "training_metrics": _metrics(
                    train,
                    {
                        row["review_id"]
                        for row in train
                        if train_scores[row["review_id"]] <= threshold
                    },
                ),
            }
        )
    result, lr_closure, violations = _method_result(
        "loo_multicue_lr_pairwise",
        "leave-one-game-out model and zero-training-wrong-merge threshold",
        rows,
        games,
        hard_rows,
        lr_direct,
        scores=lr_scores,
        thresholds=lr_thresholds,
        extra={
            "folds": lr_folds,
            "game_disjoint_feature_model": True,
            "game_disjoint_threshold_selection": True,
        },
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, lr_direct, lr_closure,
            scores=lr_scores, thresholds=lr_thresholds
        )
    )

    court_lr_scores: dict[str, float] = {}
    court_lr_thresholds: dict[str, float] = {}
    court_lr_direct: set[str] = set()
    court_lr_folds = []
    if data["court_policy"] is not None:
        for game in games:
            train = [row for row in rows if row["game"] != game]
            held = [row for row in rows if row["game"] == game]
            train_scores, held_scores, provenance = _fit_multicue_lr_with_court(
                train,
                held,
                config,
                data["court_by_id"],
                data["court_policy"],
            )
            threshold = _zero_wrong_merge_threshold(train, train_scores)
            court_lr_thresholds[game] = threshold
            court_lr_scores.update(held_scores)
            held_same = {
                row["review_id"]
                for row in held
                if held_scores[row["review_id"]] <= threshold
            }
            court_lr_direct |= held_same
            court_lr_folds.append(
                {
                    "held_game": game,
                    "held_metrics": _metrics(held, held_same),
                    "model": provenance,
                    "threshold": threshold,
                    "training_games": [value for value in games if value != game],
                    "training_metrics": _metrics(
                        train,
                        {
                            row["review_id"]
                            for row in train
                            if train_scores[row["review_id"]] <= threshold
                        },
                    ),
                }
            )
        result, court_lr_closure, violations = _method_result(
            "loo_multicue_lr_plus_court_soft",
            (
                "leave-one-game-out model and zero-training-wrong-merge threshold; "
                "court is a soft feature and unavailable pairs remain available-indicated"
            ),
            rows,
            games,
            hard_rows,
            court_lr_direct,
            scores=court_lr_scores,
            thresholds=court_lr_thresholds,
            extra={
                "court_advisory_only": True,
                "court_available_pairs": len(data["court_by_id"]),
                "court_missing_is_negative_evidence": False,
                "court_soft_feature_policy": data["court_policy"],
                "folds": court_lr_folds,
                "game_disjoint_feature_model": True,
                "game_disjoint_threshold_selection": True,
            },
        )
        result["hard_negative_violation_examples"] = violations
        methods.append(result)
        predictions.extend(
            _prediction_rows(
                result["method"],
                rows,
                court_lr_direct,
                court_lr_closure,
                scores=court_lr_scores,
                thresholds=court_lr_thresholds,
            )
        )

        court_graph_same, court_blocked_edges, court_accepted_edges = _constraint_graph(
            rows, games, court_lr_scores, court_lr_thresholds, hard_rows
        )
        court_graph_closure, court_graph_violations = _equivalence_closure(
            rows, court_graph_same, hard_rows
        )
        if court_graph_closure != court_graph_same or court_graph_violations:
            raise ConnectorBenchmarkError(
                "court constraint graph failed its hard-negative invariant"
            )
        court_graph_result = {
            "accepted_candidate_edges": len(court_accepted_edges),
            "blocked_candidate_edges": len(court_blocked_edges),
            "blocked_edges": court_blocked_edges,
            "candidate_edge_metrics_before_constraints": _metrics(
                rows, court_lr_direct
            ),
            "court_advisory_only": True,
            "court_missing_is_negative_evidence": False,
            "equivalence_closure_metrics": _metrics(rows, court_graph_same),
            "evaluation_protocol": (
                "leave-one-game-out multi-cue plus court soft edges sorted by different "
                "score; reject a union when a spatial hard negative would enter one component"
            ),
            "game_disjoint_feature_model": True,
            "game_disjoint_threshold_selection": True,
            "hard_negative_constraint_violations_after_closure": 0,
            "metrics": _metrics(rows, court_graph_same),
            "method": "loo_multicue_lr_plus_court_soft_constraint_graph",
            "per_game": _per_game_metrics(rows, games, court_graph_same),
            "score_auc_different_positive": _auc_different(rows, court_lr_scores),
            "thresholds": court_lr_thresholds,
        }
        methods.append(court_graph_result)
        predictions.extend(
            _prediction_rows(
                court_graph_result["method"],
                rows,
                court_graph_same,
                court_graph_same,
                scores=court_lr_scores,
                thresholds=court_lr_thresholds,
                blocked={row["review_id"] for row in court_blocked_edges},
            )
        )

    graph_same, blocked_edges, accepted_edges = _constraint_graph(
        rows, games, lr_scores, lr_thresholds, hard_rows
    )
    graph_closure, graph_violations = _equivalence_closure(rows, graph_same, hard_rows)
    if graph_closure != graph_same or graph_violations:
        raise ConnectorBenchmarkError("constraint graph failed its hard-negative invariant")
    graph_result = {
        "accepted_candidate_edges": len(accepted_edges),
        "blocked_candidate_edges": len(blocked_edges),
        "blocked_edges": blocked_edges,
        "candidate_edge_metrics_before_constraints": _metrics(rows, lr_direct),
        "equivalence_closure_metrics": _metrics(rows, graph_same),
        "evaluation_protocol": (
            "leave-one-game-out multi-cue edges sorted by different score; reject a union "
            "when any spatial hard-negative pair would enter one component"
        ),
        "game_disjoint_feature_model": True,
        "game_disjoint_threshold_selection": True,
        "hard_negative_constraint_violations_after_closure": 0,
        "metrics": _metrics(rows, graph_same),
        "method": "loo_multicue_lr_constraint_graph",
        "per_game": _per_game_metrics(rows, games, graph_same),
        "score_auc_different_positive": _auc_different(rows, lr_scores),
        "thresholds": lr_thresholds,
    }
    methods.append(graph_result)
    predictions.extend(
        _prediction_rows(
            graph_result["method"], rows, graph_same, graph_same,
            scores=lr_scores, thresholds=lr_thresholds,
            blocked={row["review_id"] for row in blocked_edges},
        )
    )

    structural = config.get("structural_continuation_rule")
    if not isinstance(structural, dict):
        raise ConnectorBenchmarkError("structural continuation rule is missing")
    max_gap = int(structural.get("maximum_temporal_gap_frames"))
    max_distance = _finite_number(
        structural.get("maximum_endpoint_distance_body_heights"),
        "structural maximum endpoint distance",
    )
    require_same_shot = structural.get("require_same_shot_transition")
    if max_gap < 0 or require_same_shot is not True:
        raise ConnectorBenchmarkError("structural continuation rule is invalid")
    structural_direct = {
        row["review_id"]
        for row in rows
        if row["temporal_gap_frames"] <= max_gap
        and row["endpoint_distance_body_heights"] <= max_distance
        and row["same_shot_transition"]
    }
    result, closure, violations = _method_result(
        "structural_continuation_rule",
        "fixed same-shot, temporal-gap, and endpoint-distance rule",
        rows,
        games,
        hard_rows,
        structural_direct,
        thresholds=structural,
    )
    result["hard_negative_violation_examples"] = violations
    methods.append(result)
    predictions.extend(
        _prediction_rows(result["method"], rows, structural_direct, closure)
    )

    # Optimistic diagnostics below train/tune on the same 126 reviewed pairs.
    # They describe headroom only and are never eligible for promotion.
    development_oracles = []
    pareto_points = []
    for name, predicate in (
        ("development_oracle_frozen_proxy", lambda row: True),
        (
            "development_oracle_frozen_proxy_plus_team_reject",
            lambda row: row["team_relation"] not in rejected_relations,
        ),
    ):
        eligible_for_threshold = [row for row in rows if predicate(row)]
        threshold = _zero_wrong_merge_threshold(eligible_for_threshold, frozen_scores)
        direct = {
            row["review_id"]
            for row in rows
            if predicate(row) and frozen_scores[row["review_id"]] <= threshold
        }
        result, closure, violations = _method_result(
            name,
            "all development Gold used for threshold selection and evaluation",
            rows,
            games,
            hard_rows,
            direct,
            scores=frozen_scores,
            thresholds=threshold,
            extra={
                "development_oracle": True,
                "production_promotion_allowed": False,
                "training_evaluation_same_data": True,
            },
        )
        result["hard_negative_violation_examples"] = violations
        development_oracles.append(result)
        predictions.extend(
            _prediction_rows(
                name, rows, direct, closure, scores=frozen_scores,
                thresholds=threshold, development_oracle=True
            )
        )
        pareto_points.extend(_threshold_curve(name, rows, frozen_scores, predicate))

    all_train_scores, all_scores, all_model = _fit_multicue_lr(rows, rows, config)
    if all_train_scores != all_scores:
        raise ConnectorBenchmarkError("all-data LR replay is not deterministic")
    threshold = _zero_wrong_merge_threshold(rows, all_scores)
    direct = {
        row["review_id"]
        for row in rows
        if all_scores[row["review_id"]] <= threshold
    }
    result, closure, violations = _method_result(
        "development_oracle_multicue_lr",
        "all development Gold used for model, threshold selection, and evaluation",
        rows,
        games,
        hard_rows,
        direct,
        scores=all_scores,
        thresholds=threshold,
        extra={
            "development_oracle": True,
            "model": all_model,
            "production_promotion_allowed": False,
            "training_evaluation_same_data": True,
        },
    )
    result["hard_negative_violation_examples"] = violations
    development_oracles.append(result)
    predictions.extend(
        _prediction_rows(
            result["method"], rows, direct, closure, scores=all_scores,
            thresholds=threshold, development_oracle=True
        )
    )
    pareto_points.extend(
        _threshold_curve(result["method"], rows, all_scores, lambda row: True)
    )

    method_by_name = {method["method"]: method for method in methods}
    safest = method_by_name["frozen_proxy_plus_team_reject"]
    zero_merge_main_methods = [
        method["method"]
        for method in methods
        if method["equivalence_closure_metrics"]["wrong_merge"] == 0
        and method["equivalence_closure_metrics"]["predicted_same_pairs"] > 0
    ]
    report = {
        "competition": "CBA",
        "development_benchmark": True,
        "development_oracles": development_oracles,
        "evaluation_scope": {
            **data["observed_scope"],
            "candidate_universe_complete_within_frozen_feature_scope": True,
            "global_candidate_universe_complete": False,
            "owner_review_tier": "owner_single_review",
        },
        "inputs": data["bindings"],
        "methods": methods,
        "production_change_allowed": False,
        "promotion_assessment": {
            "recommended_current_development_baseline": safest["method"],
            "recommended_current_metrics": safest["equivalence_closure_metrics"],
            "reason": (
                "only non-empty main ablation with zero reviewed wrong merge after "
                "equivalence closure; its visual score/threshold were pre-Gold, but the "
                "team hard-reject combination is development-only and was not pre-frozen"
            ),
            "test10_release_allowed": False,
            "zero_wrong_merge_nonempty_main_methods": zero_merge_main_methods,
            "blockers": [
                "global candidate universe is incomplete (96/137 components have feature evidence)",
                "same recall is only 6/26 within the reviewed feature-evidenced scope",
                "team evidence is fallible: 3/26 true-same pairs have opposite team relation",
                "the frozen proxy used temporal proxy data from overlapping development games",
                "no truly unseen game has been opened",
            ],
        },
        "schema_version": 1,
        "score_direction": "lower_score_means_more_likely_same_identity",
        "test10_opened": False,
        "threshold_rule": config.get("threshold_rule"),
        "training_allowed": False,
        "unseen_claim": False,
    }
    return {
        "pareto_points": pareto_points,
        "predictions": predictions,
        "report": report,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _reject_test10(args.output, "connector benchmark output")
        if args.output.exists():
            raise ConnectorBenchmarkError(f"output already exists: {args.output}")
        evaluated = evaluate_connector_baselines(
            args.config.resolve(), args.repo_root.resolve()
        )
        args.output.mkdir(parents=True)
        report_path = args.output / "connector_baseline_evaluation.json"
        predictions_path = args.output / "pair_predictions.jsonl"
        pareto_path = args.output / "development_threshold_curves.jsonl"
        _write_json(report_path, evaluated["report"])
        _write_jsonl(predictions_path, evaluated["predictions"])
        _write_jsonl(pareto_path, evaluated["pareto_points"])
        manifest = {
            "development_benchmark": True,
            "global_candidate_universe_complete": False,
            "inputs": evaluated["report"]["inputs"],
            "outputs": {
                report_path.name: sha256_file(report_path),
                predictions_path.name: sha256_file(predictions_path),
                pareto_path.name: sha256_file(pareto_path),
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
            "unseen_claim": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        safest = evaluated["report"]["promotion_assessment"]
        metrics = safest["recommended_current_metrics"]
        print(
            "connector benchmark: "
            f"recommended={safest['recommended_current_development_baseline']} "
            f"wrong_merge={metrics['wrong_merge']} "
            f"same_connected={metrics['same_pairs_connected']}/{metrics['same_pairs']} "
            "production_change_allowed=false",
            flush=True,
        )
        return 0
    except (
        ConnectorBenchmarkError,
        ReadinessError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"connector benchmark failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
