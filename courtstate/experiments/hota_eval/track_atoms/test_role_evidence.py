"""Unit tests for role_evidence.py — missing/conflict/contamination/determinism.

These tests cover the role Gold review contract: missing evidence stays
explicitly missing (never zero), detector class / team / number are advisory
only, and construction is deterministic across repeated calls.  No test reads
test10.
"""

from __future__ import annotations

import copy

import pytest

from role_evidence import (
    MISSING,
    RoleEvidence,
    build_evidence_for_observation,
    build_role_evidence,
    box_metrics,
)


def _gold_row(**overrides: object) -> dict:
    base: dict = {
        "frame_idx": "120",
        "shot_id": "0",
        "cls": "player",
        "score": "0.92236328125",
        "source_tracklet_key": "0:2",
        "tracklet_id": "2",
        "identity_component_id": "gold-component-abc",
        "review_tier": "independent_dual_review",
        "x1": "439",
        "y1": "256",
        "x2": "523",
        "y2": "392",
    }
    base.update(overrides)
    return base


def test_box_metrics_reports_height_width_aspect_and_edge() -> None:
    metrics = box_metrics((10, 20, 110, 420))
    assert metrics["status"] == "observed"
    assert metrics["height"] == 400.0
    assert metrics["width"] == 100.0
    assert metrics["aspect_ratio"] == 0.25
    assert metrics["touches_frame_edge"] is False


def test_box_metrics_rejects_non_positive_box_without_raising() -> None:
    metrics = box_metrics((100, 100, 100, 100))
    assert metrics["status"] == "rejected"
    assert metrics["reason"] == "non_positive_box_size"


def test_missing_team_and_features_stay_explicit_missing_not_zero() -> None:
    record = build_evidence_for_observation(
        game="test9",
        gold_row=_gold_row(),
        team_row=None,
        det_feature=None,
        same_frame_player_count=None,
    )
    assert isinstance(record, RoleEvidence)
    assert record.evidence["team_observed"]["status"] == MISSING
    assert record.evidence["deterministic_features"]["status"] == MISSING
    assert record.evidence["same_frame_player_count"]["status"] == MISSING
    # A missing team must never be coerced to a team value or to a zero score.
    assert "value" not in record.evidence["team_observed"]


def test_detector_class_is_advisory_not_a_label() -> None:
    # test11 facts: a referee can carry cls=player.  The evidence must record
    # the class verbatim but never convert it into a role verdict.
    record = build_evidence_for_observation(
        game="test11",
        gold_row=_gold_row(cls="player"),
        team_row=None,
        det_feature=None,
        same_frame_player_count=None,
    )
    assert record.evidence["detector_class"] == {"status": "observed", "value": "player"}
    assert record.evidence["detector_score"]["value"] == pytest.approx(0.92236328125)


def test_missing_detector_class_and_malformed_score_stay_missing() -> None:
    record = build_evidence_for_observation(
        game="test9",
        gold_row=_gold_row(cls=None, score="not_a_number"),
        team_row=None,
        det_feature=None,
        same_frame_player_count=None,
    )
    assert record.evidence["detector_class"]["status"] == MISSING
    assert record.evidence["detector_score"]["status"] == MISSING


def test_observation_key_is_deterministic_and_unique_per_frame_tracklet() -> None:
    record_a = build_evidence_for_observation(
        game="test9",
        gold_row=_gold_row(),
        team_row=None,
        det_feature=None,
        same_frame_player_count=None,
    )
    record_b = build_evidence_for_observation(
        game="test9",
        gold_row=_gold_row(),
        team_row=None,
        det_feature=None,
        same_frame_player_count=None,
    )
    assert record_a.observation_key == record_b.observation_key
    assert record_a.observation_key == "test9::0:2::f120::2"


def test_build_role_evidence_rejects_sealed_test10_game() -> None:
    with pytest.raises(ValueError, match="sealed test10"):
        build_role_evidence(
            gold_rows=[],
            team_rows=None,
            det_features=None,
            game="test10",
        )


def test_build_role_evidence_counts_coverage_and_keeps_missing_explicit() -> None:
    gold_rows = [
        _gold_row(frame_idx="120", tracklet_id="2", shot_id="0"),
        _gold_row(frame_idx="121", tracklet_id="2", shot_id="0"),
        _gold_row(frame_idx="120", tracklet_id="7", shot_id="0"),  # same frame co-occur
    ]
    # Only frame 120 / tracklet 2 has team evidence; the rest stay missing.
    team_rows = [
        {"frame_idx": "120", "tracklet_id": "2", "team": "A"},
    ]
    report = build_role_evidence(
        gold_rows=gold_rows,
        team_rows=team_rows,
        det_features=None,
        game="test9",
    )
    assert len(report.records) == 3
    # Coverage must show 1 observed team and 2 missing.
    assert report.coverage["team_observed"]["observed"] == 1
    assert report.coverage["team_observed"][MISSING] == 2
    assert report.coverage["deterministic_features"][MISSING] == 3
    # Co-occurrence: frame 120 has 2 observations -> each sees 1 other.
    same_frame_values = sorted(
        r.evidence["same_frame_player_count"].get("value", -1) for r in report.records
        if r.evidence["same_frame_player_count"]["status"] == "observed"
    )
    # frame 120 rows report 1 other (twice), frame 121 reports 0 others.
    assert same_frame_values == [0, 1, 1]


def test_build_role_evidence_is_deterministic_across_repeat_calls() -> None:
    gold_rows = [
        _gold_row(frame_idx="120", tracklet_id="2"),
        _gold_row(frame_idx="121", tracklet_id="2"),
    ]
    team_rows = [{"frame_idx": "120", "tracklet_id": "2", "team": "A"}]
    first = build_role_evidence(
        gold_rows=copy.deepcopy(gold_rows),
        team_rows=copy.deepcopy(team_rows),
        det_features=None,
        game="test9",
    )
    second = build_role_evidence(
        gold_rows=copy.deepcopy(gold_rows),
        team_rows=copy.deepcopy(team_rows),
        det_features=None,
        game="test9",
    )
    assert first == second


def test_records_are_immutable_frozen_dataclasses() -> None:
    record = build_evidence_for_observation(
        game="test9",
        gold_row=_gold_row(),
        team_row=None,
        det_feature=None,
        same_frame_player_count=None,
    )
    with pytest.raises(Exception):
        record.game = "mutated"  # type: ignore[misc]
