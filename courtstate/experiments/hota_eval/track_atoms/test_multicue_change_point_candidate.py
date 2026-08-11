from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluate_multicue_change_point_candidate import (
    _choose_rule,
    _decision,
    _endpoint_features,
    _metrics,
    _number_consensus,
    _pose_embedding,
    _structured_decision,
    _suppress,
    main,
)


def _sample(index: int, frame: int, x: float, score: float = 0.9) -> dict:
    return {
        "bbox_xyxy": [x, 0.0, x + 10.0, 20.0],
        "feature_index": index,
        "frame_idx": frame,
        "game": "game-a",
        "raw_tracklet_key": "0:1",
        "score": score,
    }


def test_endpoint_features_keep_missing_team_unknown_and_compute_motion() -> None:
    rows = [
        _sample(0, 0, 0.0),
        _sample(1, 1, 1.0),
        _sample(2, 2, 2.0, 0.5),
        _sample(3, 3, 20.0),
        _sample(4, 4, 21.0),
        _sample(5, 5, 22.0),
    ]
    features = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    tracks = {("game-a", "0:1"): rows}
    positions = {index: (("game-a", "0:1"), index) for index in range(6)}
    policy = {
        "context_observations": 3,
        "minimum_context_observations": 3,
        "team_stable_fraction": 0.75,
    }
    result = _endpoint_features(
        features, tracks, positions, {}, {}, {}, 2, 3, policy
    )
    assert result["context_eligible"] is True
    assert result["appearance_anchor_distance"] == 1.0
    assert result["appearance_window_distance"] == 1.0
    assert result["motion_prediction_residual"] > 0.5
    assert result["occlusion_score_drop"] > 0
    assert result["left_team"] is None
    assert result["right_team"] is None
    assert result["team_flip"] is False


def test_decision_never_uses_team_or_appearance_alone() -> None:
    row = {
        "appearance_anchor_distance": 0.8,
        "appearance_window_distance": 0.7,
        "context_eligible": True,
        "motion_jump_per_frame": 0.01,
        "team_flip": True,
    }
    base = {
        "appearance_anchor_min": 0.5,
        "appearance_window_min": 0.5,
        "secondary_field": "motion_jump_per_frame",
        "secondary_min": 0.1,
    }
    assert _decision(row, {**base, "allow_legacy_team_flip": False})[0] is False
    assert _decision(row, {**base, "allow_legacy_team_flip": True})[0] is True
    assert _decision(
        {**row, "appearance_anchor_distance": 0.1},
        {**base, "allow_legacy_team_flip": True},
    )[0] is False


def test_structured_rule_distinguishes_correlated_colour_from_independent_gate() -> None:
    row = {
        "appearance_anchor_distance": 0.2,
        "jersey_window_distance": 0.6,
        "pose_torso_window_distance": 0.5,
    }
    colour_only = {
        "independent_semantic_families": 1,
        "jersey_window_min": 0.5,
        "pose_torso_window_min": 0.4,
        "rule_kind": "dual_colour_localization_consensus",
    }
    independent = {
        **colour_only,
        "appearance_anchor_min": 0.3,
        "independent_semantic_families": 2,
        "rule_kind": "osnet_anchor_and_dual_colour_consensus",
    }
    assert _structured_decision(row, colour_only)[0] is True
    assert _structured_decision(row, independent)[0] is False
    assert _structured_decision(
        {**row, "appearance_anchor_distance": 0.35}, independent
    )[0] is True


def test_number_consensus_requires_full_digits_time_buckets_and_dominance() -> None:
    policy = {
        "bucket_frames": 8,
        "minimum_fraction": 0.8,
        "minimum_temporal_buckets": 2,
        "minimum_votes": 3,
    }
    safe = _number_consensus(
        [
            {"frame_idx": 0, "number": 22, "ones": 2, "tens": 2},
            {"frame_idx": 8, "number": 22, "ones": 2, "tens": 2},
            {"frame_idx": 16, "number": 22, "ones": 2, "tens": 2},
            {"frame_idx": 17, "number": 2, "ones": 2, "tens": None},
        ],
        policy,
    )
    assert safe["safe"] is True
    assert safe["consensus_number"] == 22
    noisy = _number_consensus(
        [
            {"frame_idx": 0, "number": 22, "ones": 2, "tens": 2},
            {"frame_idx": 8, "number": 22, "ones": 2, "tens": 2},
            {"frame_idx": 16, "number": 22, "ones": 2, "tens": 2},
            {"frame_idx": 17, "number": 21, "ones": 1, "tens": 2},
        ],
        policy,
    )
    assert noisy["safe"] is False
    assert noisy["consensus_number"] is None


def test_pose_colour_embedding_treats_hue_as_circular() -> None:
    near_zero = _pose_embedding([1, 100, 100, 100, 128, 128])
    near_wrap = _pose_embedding([179, 100, 100, 100, 128, 128])
    opposite = _pose_embedding([90, 100, 100, 100, 128, 128])
    assert np.linalg.norm(near_zero - near_wrap) < np.linalg.norm(
        near_zero - opposite
    )


def test_suppression_and_metrics_count_pair_and_component_safety_separately() -> None:
    first = {
        "boundary_id": "a",
        "candidate_strength": 2.0,
        "game": "game-a",
        "gold_adjacent_same_component": True,
        "left_frame": 10,
        "raw_tracklet_key": "0:1",
        "right_frame": 11,
    }
    nearby = {
        **first,
        "boundary_id": "b",
        "candidate_strength": 1.0,
        "left_frame": 12,
        "right_frame": 13,
    }
    kept = _suppress([nearby, first], separation_frames=3)
    assert [row["boundary_id"] for row in kept] == ["a"]
    temporal = [
        {
            "game": "game-a",
            "held_diagnostic": False,
            "label": "same_identity",
            "left_frame": 9,
            "pair_id": "game-a::same",
            "raw_tracklet_key": "0:1",
            "right_frame": 12,
        }
    ]
    metrics = _metrics(kept, temporal, {"game-a"})
    assert metrics["gold_internal_wrong_cut"] == 1
    assert metrics["pair_wrong_cut"] == 1
    assert metrics["scored_wrong_cut"] == 2


def test_rule_selection_uses_training_games_only_and_requires_zero_wrong_cut() -> None:
    def metric(wrong: int, true: int) -> dict:
        return {
            "candidate_boundaries": true + wrong,
            "clean_pairs": 1,
            "correct_same": 1 - min(wrong, 1),
            "different_pairs": 1,
            "gold_internal_wrong_cut": 0,
            "missed_cut": 1 - true,
            "pair_wrong_cut": wrong,
            "same_pairs": 1,
            "scored_wrong_cut": wrong,
            "true_cut": true,
            "unique_different_boundaries": 1,
            "unique_true_cut": true,
            "unknown_or_outside_gold_candidates": 0,
        }

    conservative = {
        "params": {
            "allow_legacy_team_flip": False,
            "appearance_anchor_min": 0.8,
            "appearance_window_min": 0.8,
            "secondary_field": "motion_jump_per_frame",
            "secondary_min": 0.3,
        },
        "per_game": {"game-a": metric(0, 0), "game-b": metric(0, 0)},
    }
    unsafe = {
        "params": {
            **conservative["params"],
            "appearance_anchor_min": 0.2,
        },
        "per_game": {"game-a": metric(1, 1), "game-b": metric(0, 1)},
    }
    chosen = _choose_rule([unsafe, conservative], {"game-a"})
    assert chosen["params"] == conservative["params"]


def test_test10_output_is_rejected_before_inputs_are_read(tmp_path: Path) -> None:
    assert main(
        [
            "--feature-cache",
            str(tmp_path / "missing"),
            "--source-frames",
            str(tmp_path / "missing-frames"),
            "--output",
            str(tmp_path / "test10-result"),
        ]
    ) == 2
