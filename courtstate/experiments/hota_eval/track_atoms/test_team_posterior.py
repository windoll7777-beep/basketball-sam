"""Pure tests for observation-level team posterior and reject options."""

from __future__ import annotations

import pytest

from evaluate_team_posterior_candidate import TeamPosteriorBenchmarkError, _reject_test10
from team_posterior import fit_team_posterior, summarize_track_team


def _feature(tid: int, frame: int, value: float, *, isolated: bool = True) -> dict:
    return {
        "tracklet_id": tid,
        "frame_idx": frame,
        "feature": [value + 0.01 * ((frame + index) % 3) for index in range(6)],
        "isolated": isolated,
    }


def test_team_mixture_orients_from_anchor_and_rejects_extreme_outlier() -> None:
    rows = [
        *[_feature(1, frame, 0.0) for frame in range(12)],
        *[_feature(2, frame + 20, 10.0) for frame in range(12)],
        _feature(3, 99, 100.0, isolated=False),
    ]
    predictions, model = fit_team_posterior(rows, {1: "A"})
    by_tid = {}
    for row in predictions:
        by_tid.setdefault(row["tracklet_id"], []).append(row)
    assert {row["team"] for row in by_tid[1]} == {"A"}
    assert {row["team"] for row in by_tid[2]} == {"B"}
    assert by_tid[3][0]["status"] == "outlier"
    assert model["single_anchor_complement_inference"] is True
    assert model["team_probability_calibrated"] is False


def test_team_mixture_without_anchor_keeps_component_semantics_unknown() -> None:
    rows = [
        *[_feature(1, frame, 0.0) for frame in range(12)],
        *[_feature(2, frame + 20, 10.0) for frame in range(12)],
    ]
    predictions, model = fit_team_posterior(rows, {})
    assert {row["team"] for row in predictions} == {"unknown"}
    assert {row["status"] for row in predictions} == {"cluster_only"}
    assert model["component_to_team"] == {}


def test_track_summary_preserves_transition_and_outlier() -> None:
    rows = []
    for frame, team in enumerate(["A"] * 6 + ["B"] * 6):
        rows.append({"tracklet_id": 2, "frame_idx": frame, "team": team, "status": "accepted"})
    for frame in range(6):
        rows.append({
            "tracklet_id": 17,
            "frame_idx": frame,
            "team": "unknown" if frame < 4 else "A",
            "status": "outlier" if frame < 4 else "accepted",
        })
    for frame in range(10):
        rows.append({"tracklet_id": 27, "frame_idx": frame, "team": "A", "status": "accepted"})
    summary = summarize_track_team(rows)
    assert summary[2]["status"] == "suspected_team_transition"
    assert summary[17]["status"] == "outlier"
    assert summary[27]["status"] == "accepted" and summary[27]["team"] == "A"


def test_team_posterior_benchmark_rejects_test10_paths() -> None:
    _reject_test10({"test10_opened": False, "path": "outputs/test11/frames"})
    with pytest.raises(TeamPosteriorBenchmarkError, match="test10"):
        _reject_test10({"path": "outputs/test10/frames"})
