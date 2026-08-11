from __future__ import annotations

from pathlib import Path

import numpy as np

from build_gta_official_splitter_feature_cache import (
    _frame_hashes,
    _sample_id,
    main as build_cache_main,
)
from evaluate_gta_official_splitter_candidate import (
    _assign,
    _bind_pairs,
    _component_metrics,
    _metrics,
    _official_labels,
    main as evaluate_main,
)


def test_official_dbscan_replay_splits_clear_clusters_and_limits_k() -> None:
    scaled = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
            [0.01, 0.99],
            [-1.0, 0.0],
            [-0.99, 0.01],
        ],
        dtype=np.float32,
    )
    labels = _official_labels(scaled, eps=0.05, min_samples=2, max_k=2)
    assert len(np.unique(labels)) == 2
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]


def test_short_tracks_remain_unsplit_and_conserve_observations() -> None:
    tracks = {
        ("game-a", "raw-a"): {
            "feature_indices": [0, 1],
            "scaled": np.asarray([[1.0, 0.0], [-1.0, 0.0]]),
        }
    }
    params = {"eps": 0.1, "max_k": 3, "min_len": 3, "min_samples": 1}
    assignments, stats = _assign(params, tracks, 2)
    assert assignments.tolist() == [0, 0]
    assert stats["eligible_tracks"] == 0
    assert stats["observation_conservation"] is True
    assert stats["output_observations"] == 2


def test_pair_metrics_distinguish_wrong_and_missed_cuts() -> None:
    pairs = [
        {
            "game": "game-a",
            "label": "same_identity",
            "left_feature_index": 0,
            "right_feature_index": 1,
        },
        {
            "game": "game-a",
            "label": "different_identity",
            "left_feature_index": 2,
            "right_feature_index": 3,
        },
    ]
    metrics = _metrics(pairs, np.asarray([0, 1, 0, 0]))
    assert metrics["wrong_cut"] == 1
    assert metrics["missed_cut"] == 1
    assert metrics["true_cut"] == 0
    assert metrics["automatic_pair_coverage"] == 1.0


def test_full_component_metric_catches_internal_fragmentation() -> None:
    groups = {
        ("game-a", "component-a"): {
            "feature_indices": [0, 1, 2],
            "game": "game-a",
            "raw_tracklet_key": "raw-a",
        },
        ("game-b", "component-b"): {
            "feature_indices": [3, 4],
            "game": "game-b",
            "raw_tracklet_key": "raw-b",
        },
    }
    metrics = _component_metrics(groups, np.asarray([0, 0, 1, 2, 2]))
    assert metrics["fragmented_components"] == 1
    assert metrics["wrong_cut_observations"] == 1
    assert metrics["component_observation_accuracy"] == 0.8


def test_temporal_anchors_bind_by_game_frame_and_exact_bbox() -> None:
    samples = [
        {
            "bbox_xyxy": [1.0, 2.0, 3.0, 4.0],
            "feature_index": 0,
            "frame_idx": 10,
            "game": "game-a",
            "raw_tracklet_key": "raw-a",
        },
        {
            "bbox_xyxy": [2.0, 3.0, 4.0, 5.0],
            "feature_index": 1,
            "frame_idx": 11,
            "game": "game-a",
            "raw_tracklet_key": "raw-a",
        },
    ]
    pair = {
        "game": "game-a",
        "label": "different_identity",
        "left": {
            "observations": [
                {"frame_idx": 10, "x1": 1, "x2": 3, "y1": 2, "y2": 4}
            ]
        },
        "left_anchor": 10,
        "review_id": "pair-a",
        "right": {
            "observations": [
                {"frame_idx": 11, "x1": 2, "x2": 4, "y1": 3, "y2": 5}
            ]
        },
        "right_anchor": 11,
    }
    result = _bind_pairs([pair], samples)
    assert result[0]["left_feature_index"] == 0
    assert result[0]["right_feature_index"] == 1
    assert result[0]["raw_tracklet_key"] == "raw-a"


def test_frame_binding_and_sample_ids_are_fail_closed() -> None:
    manifest = {
        "output": {
            "frames": [
                {"frame_idx": 7, "sha256": "a" * 64},
                {"frame_idx": 8, "sha256": "b" * 64},
            ]
        }
    }
    assert _frame_hashes(manifest, "game-a") == {7: "a" * 64, 8: "b" * 64}
    first = _sample_id("game-a", "raw-a", 7, [1.0, 2.0, 3.0, 4.0])
    second = _sample_id("game-a", "raw-a", 7, [1.0, 2.0, 3.0, 4.0])
    assert first == second


def test_test10_paths_are_rejected_before_work(tmp_path: Path) -> None:
    forbidden = tmp_path / "test10-cache"
    assert build_cache_main(["--output", str(forbidden)]) == 2
    assert evaluate_main(
        [
            "--feature-cache",
            str(tmp_path / "unused-cache"),
            "--output",
            str(forbidden),
        ]
    ) == 2
