from __future__ import annotations

from evaluate_occlusion_reacquisition_candidates import (
    _metrics,
    _motion_score,
    _stable_endpoint_component,
    _stable_team,
)


def box_row(frame: int, x: int, height: int = 20) -> dict:
    return {
        "frame_idx": frame,
        "x1": x,
        "x2": x + 10,
        "y1": 0,
        "y2": height,
    }


def test_stable_endpoint_uses_latest_source_and_earliest_target_gold() -> None:
    index = {
        (1, 2, 3): "A",
        (1, 2, 5): None,
        (1, 2, 7): "B",
    }
    assert _stable_endpoint_component(index, 1, 2, 5, side="source") == ("A", 3)
    assert _stable_endpoint_component(index, 1, 2, 5, side="target") == ("B", 7)


def test_delayed_motion_prefers_linear_continuation() -> None:
    source = [box_row(0, 0), box_row(1, 2), box_row(2, 4)]
    continued = [box_row(3, 6), box_row(4, 8), box_row(5, 10)]
    diverged = [box_row(3, 6), box_row(4, 18), box_row(5, 30)]
    assert _motion_score(source, continued, 3) < _motion_score(source, diverged, 3)


def test_metrics_do_not_count_unknown_top1_as_correct_or_wrong_gold() -> None:
    events = [{"event_id": "e", "same_candidate_count": 1}]
    ranked = {
        "e": [
            {"gold_relation": "unknown_or_outside"},
            {"gold_relation": "same_identity"},
        ]
    }
    result = _metrics(events, ranked, 2)
    assert result["top1_same"] == 0
    assert result["top1_wrong_different"] == 0
    assert result["top1_unknown_or_outside"] == 1
    assert result["top2_contains_same"] == 1


def test_stable_team_rejects_short_or_mixed_tracks() -> None:
    assert _stable_team([{"team": "A"}] * 3, 3, 0.75) == "A"
    assert _stable_team([{"team": "A"}] * 2, 3, 0.75) is None
    assert _stable_team([{"team": "A"}, {"team": "B"}], 2, 0.75) is None
