from __future__ import annotations

import json
import math
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import sha256_file
from evaluate_cross_track_connector_baselines import (
    DIFFERENT,
    SAME,
    _constraint_graph,
    _equivalence_closure,
    _zero_wrong_merge_threshold,
    evaluate_connector_baselines,
    main,
)


VISUAL_FEATURES = [
    "d_shoe",
    "d_face",
    "d_knee_r",
    "d_knee_l",
    "d_skin",
    "d_upperarm",
]
MULTICUE_FEATURES = VISUAL_FEATURES + [
    "log1p_temporal_gap_frames",
    "endpoint_distance_body_heights",
    "same_shot_transition",
    "team_relation_same",
    "team_relation_opposite",
]


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def bind(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def candidate(
    game: str,
    index: int,
    score: float,
    *,
    team_relation: str,
) -> dict:
    return {
        "endpoint_distance_body_heights": 0.25,
        "game": game,
        "left_component_id": f"{game}-left-{index}",
        "left_raw_track_key": f"raw-left-{index}",
        "review_id": f"{game}-review-{index}",
        "right_component_id": f"{game}-right-{index}",
        "right_raw_track_key": f"raw-right-{index}",
        "same_shot_transition": True,
        "team_relation": team_relation,
        "temporal_gap_frames": 5,
        "visual_different_score": score,
        "visual_distances": {
            "d_face": 0.0,
            "d_knee_l": 0.0,
            "d_knee_r": 0.0,
            "d_shoe": score,
            "d_skin": 0.0,
            "d_upperarm": 0.0,
        },
    }


def make_fixture(root: Path) -> Path:
    games = ["game-a", "game-b", "game-c"]
    source_package = root / "source"
    source_package.mkdir()
    private_rows = []
    relations = []
    explicit = []
    for game in games:
        same = candidate(game, 1, -1.0, team_relation="same")
        different_score = -2.0 if game == "game-a" else 1.0
        different_team = "opposite" if game == "game-a" else "same"
        different = candidate(
            game, 2, different_score, team_relation=different_team
        )
        for row, label in ((same, SAME), (different, DIFFERENT)):
            private_rows.append(row)
            relation = {
                "evaluation_eligible": True,
                "exclusion_reason": None,
                "game": game,
                "label": label,
                "left_component_id": row["left_component_id"],
                "left_raw_track_key": row["left_raw_track_key"],
                "owner_rechecked": False,
                "review_id": row["review_id"],
                "review_tier": "owner_single_review",
                "right_component_id": row["right_component_id"],
                "right_raw_track_key": row["right_raw_track_key"],
            }
            relations.append(relation)
            explicit.append(
                {
                    **relation,
                    "evaluation_allowed": True,
                    "gold_source": "explicit_owner_single_review",
                    "training_allowed": False,
                }
            )
    write_jsonl(source_package / "private_manifest.jsonl", private_rows)
    source_manifest = {
        "candidate_only": True,
        "global_candidate_universe_complete": False,
        "outputs": {
            "private_manifest.jsonl": sha256_file(
                source_package / "private_manifest.jsonl"
            )
        },
        "review_cases": 6,
        "schema_version": 1,
        "summary": {
            "games": {
                game: {
                    "components": 4,
                    "components_with_feature_evidence": 4,
                }
                for game in games
            }
        },
        "test10_opened": False,
    }
    write_json(source_package / "manifest.json", source_manifest)

    gold_package = root / "gold"
    gold_package.mkdir()
    write_jsonl(gold_package / "reviewed_relations.jsonl", relations)
    hard = {
        "evaluation_allowed": True,
        "evaluation_eligible": True,
        "game": "game-a",
        "gold_source": "spatial_same_frame_logic_from_component_gold",
        "label": DIFFERENT,
        "left_component_id": "game-a-hard-left",
        "right_component_id": "game-a-hard-right",
        "training_allowed": False,
    }
    write_jsonl(gold_package / "connector_gold_pairs.jsonl", explicit + [hard])
    gold_manifest = {
        "competition": "CBA",
        "development_gold_eligible": True,
        "evaluation_allowed": True,
        "global_candidate_universe_complete": False,
        "independent_dual_review": False,
        "inputs": {
            "source_manifest": bind(source_package / "manifest.json"),
        },
        "outputs": {
            "connector_gold_pairs.jsonl": sha256_file(
                gold_package / "connector_gold_pairs.jsonl"
            ),
            "reviewed_relations.jsonl": sha256_file(
                gold_package / "reviewed_relations.jsonl"
            ),
        },
        "production_change_allowed": False,
        "review_tier": "owner_single_review",
        "schema_version": 1,
        "summary": {
            "derived_spatial_same_frame_different_pairs": 1,
            "excluded_owner_reviewed_pairs": 0,
            "owner_reviewed_pairs": 6,
        },
        "test10_opened": False,
        "training_allowed": False,
    }
    write_json(gold_package / "manifest.json", gold_manifest)

    court_package = root / "court"
    court_package.mkdir()
    court_rows = [
        {
            "game": row["game"],
            "label": relation["label"],
            "review_id": row["review_id"],
            "speed_mps": 1.0 if relation["label"] == SAME else 5.0,
        }
        for row, relation in zip(private_rows, relations)
    ]
    write_jsonl(court_package / "court_pair_diagnostics.jsonl", court_rows)
    write_json(
        court_package / "manifest.json",
        {
            "advisory_only": True,
            "inputs": {"owner_gold_manifest": bind(gold_package / "manifest.json")},
            "outputs": {
                "court_pair_diagnostics.jsonl": sha256_file(
                    court_package / "court_pair_diagnostics.jsonl"
                )
            },
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
        },
    )

    proxy_report = root / "proxy.json"
    write_json(
        proxy_report,
        {
            "config": {"features": VISUAL_FEATURES},
            "model": {
                "coef": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "intercept": 0.0,
                "mu": [0.0] * 6,
                "sd": [1.0] * 6,
            },
            "tune": {"threshold": -0.5},
        },
    )
    config = root / "config.json"
    write_json(
        config,
        {
            "competition": "CBA",
            "court_pair_diagnostics_manifest": bind(court_package / "manifest.json"),
            "court_soft_feature_policy": {
                "feature_names": [
                    "log1p_clipped_court_required_speed_mps",
                    "court_available",
                ],
                "maximum_speed_clip_mps": 20.0,
                "missing_value_policy": (
                    "training_fold_available_log_speed_median_plus_availability_indicator"
                ),
            },
            "development_games": games,
            "expected_scope": {
                "candidate_pairs": 6,
                "components": 12,
                "components_with_feature_evidence": 12,
                "eligible_different_pairs": 3,
                "eligible_same_pairs": 3,
                "excluded_reviewed_pairs": 0,
                "spatial_hard_negative_pairs": 1,
            },
            "frozen_proxy_report": bind(proxy_report),
            "frozen_proxy_threshold": -0.5,
            "multicue_features": MULTICUE_FEATURES,
            "multicue_logistic_regression": {
                "C": 1.0,
                "max_iter": 1000,
                "random_state": 0,
                "solver": "lbfgs",
                "standardization": "training_fold_population_mean_std",
                "tol": 0.0001,
            },
            "owner_gold_manifest": bind(gold_package / "manifest.json"),
            "schema_version": 1,
            "source_candidate_manifest": bind(source_package / "manifest.json"),
            "structural_continuation_rule": {
                "maximum_endpoint_distance_body_heights": 1.0,
                "maximum_temporal_gap_frames": 30,
                "require_same_shot_transition": True,
            },
            "team_reject_relations": ["opposite"],
            "test10_opened": False,
            "threshold_rule": (
                "predict_same_below_nextafter_minimum_training_different_score"
            ),
            "visual_features": VISUAL_FEATURES,
        },
    )
    return config


def test_frozen_team_reject_is_reported_separately_from_frozen_score(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path)
    evaluated = evaluate_connector_baselines(config, tmp_path)
    methods = {row["method"]: row for row in evaluated["report"]["methods"]}
    frozen = methods["frozen_proxy_threshold_only"]["equivalence_closure_metrics"]
    frozen_team = methods["frozen_proxy_plus_team_reject"][
        "equivalence_closure_metrics"
    ]
    assert frozen["same_pairs_connected"] == 3
    assert frozen["wrong_merge"] == 1
    assert frozen_team["same_pairs_connected"] == 3
    assert frozen_team["wrong_merge"] == 0
    assert evaluated["report"]["production_change_allowed"] is False
    assert evaluated["report"]["test10_opened"] is False


def test_court_is_a_fold_local_soft_feature_not_a_hard_gate(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    evaluated = evaluate_connector_baselines(config, tmp_path)
    methods = {row["method"]: row for row in evaluated["report"]["methods"]}
    court = methods["loo_multicue_lr_plus_court_soft"]
    assert court["court_advisory_only"] is True
    assert court["court_missing_is_negative_evidence"] is False
    assert court["court_available_pairs"] == 6
    assert len(court["folds"]) == 3
    assert all(
        fold["model"]["court_available_training_pairs"] == 4
        for fold in court["folds"]
    )
    graph = methods["loo_multicue_lr_plus_court_soft_constraint_graph"]
    assert graph["hard_negative_constraint_violations_after_closure"] == 0


def test_tampered_court_diagnostics_fail_closed(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    diagnostics = tmp_path / "court" / "court_pair_diagnostics.jsonl"
    diagnostics.write_text(diagnostics.read_text() + "\n", encoding="utf-8")
    output = tmp_path / "out"
    assert main(
        [
            "--config",
            str(config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()


def test_missing_court_pair_stays_available_with_fold_local_imputation(
    tmp_path: Path,
) -> None:
    config_path = make_fixture(tmp_path)
    diagnostics = tmp_path / "court" / "court_pair_diagnostics.jsonl"
    rows = [json.loads(line) for line in diagnostics.read_text().splitlines()][1:]
    write_jsonl(diagnostics, rows)
    manifest_path = tmp_path / "court" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["court_pair_diagnostics.jsonl"] = sha256_file(diagnostics)
    write_json(manifest_path, manifest)
    config = json.loads(config_path.read_text())
    config["court_pair_diagnostics_manifest"] = bind(manifest_path)
    write_json(config_path, config)

    evaluated = evaluate_connector_baselines(config_path, tmp_path)
    method = next(
        row
        for row in evaluated["report"]["methods"]
        if row["method"] == "loo_multicue_lr_plus_court_soft"
    )
    assert method["court_available_pairs"] == 5
    assert method["metrics"]["evaluated_pairs"] == 6
    assert any(
        fold["model"]["court_available_training_pairs"] < 4
        for fold in method["folds"]
    )


def test_zero_merge_threshold_excludes_minimum_different_score() -> None:
    rows = [
        {"label": SAME, "review_id": "same"},
        {"label": DIFFERENT, "review_id": "different"},
    ]
    scores = {"same": -1.0, "different": -0.5}
    threshold = _zero_wrong_merge_threshold(rows, scores)
    assert threshold == math.nextafter(-0.5, -math.inf)
    assert scores["different"] > threshold


def test_constraint_graph_blocks_transitive_hard_negative() -> None:
    rows = [
        {
            "game": "game-a",
            "label": SAME,
            "left_component_id": "A",
            "review_id": "AB",
            "right_component_id": "B",
        },
        {
            "game": "game-a",
            "label": SAME,
            "left_component_id": "B",
            "review_id": "BC",
            "right_component_id": "C",
        },
    ]
    hard = [
        {
            "game": "game-a",
            "left_component_id": "A",
            "right_component_id": "C",
        }
    ]
    predicted, blocked, accepted = _constraint_graph(
        rows,
        ["game-a"],
        {"AB": -2.0, "BC": -1.0},
        {"game-a": 0.0},
        hard,
    )
    assert predicted == {"AB"}
    assert accepted == {"AB"}
    assert [row["review_id"] for row in blocked] == ["BC"]
    closure, violations = _equivalence_closure(rows, predicted, hard)
    assert closure == {"AB"}
    assert violations == []


def test_main_writes_checksum_bound_outputs_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path)
    output = tmp_path / "out"
    args = [
        "--config",
        str(config),
        "--repo-root",
        str(tmp_path),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["test10_opened"] is False
    assert manifest["production_change_allowed"] is False
    assert set(manifest["outputs"]) == {
        "connector_baseline_evaluation.json",
        "development_threshold_curves.jsonl",
        "pair_predictions.jsonl",
    }
    replay = tmp_path / "out-replay"
    replay_args = args[:-1] + [str(replay)]
    assert main(replay_args) == 0
    for name in (*manifest["outputs"], "manifest.json"):
        assert (output / name).read_bytes() == (replay / name).read_bytes()
    assert main(args) == 2


def test_tampered_candidate_rows_fail_closed_without_output(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    private = tmp_path / "source" / "private_manifest.jsonl"
    private.write_text(private.read_text() + "\n", encoding="utf-8")
    output = tmp_path / "out"
    assert main(
        [
            "--config",
            str(config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()


def test_rebound_but_unreplayable_visual_score_fails_closed(tmp_path: Path) -> None:
    config_path = make_fixture(tmp_path)
    private_path = tmp_path / "source" / "private_manifest.jsonl"
    rows = [json.loads(line) for line in private_path.read_text().splitlines()]
    rows[0]["visual_different_score"] = -9.0
    write_jsonl(private_path, rows)

    source_path = tmp_path / "source" / "manifest.json"
    source = json.loads(source_path.read_text())
    source["outputs"]["private_manifest.jsonl"] = sha256_file(private_path)
    write_json(source_path, source)

    gold_path = tmp_path / "gold" / "manifest.json"
    gold = json.loads(gold_path.read_text())
    gold["inputs"]["source_manifest"] = bind(source_path)
    write_json(gold_path, gold)

    config = json.loads(config_path.read_text())
    config["source_candidate_manifest"] = bind(source_path)
    config["owner_gold_manifest"] = bind(gold_path)
    write_json(config_path, config)

    output = tmp_path / "out"
    assert main(
        [
            "--config",
            str(config_path),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()


def test_rejects_test10_output_path(tmp_path: Path) -> None:
    config = make_fixture(tmp_path)
    output = tmp_path / "test10-output"
    assert main(
        [
            "--config",
            str(config),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    ) == 2
    assert not output.exists()
