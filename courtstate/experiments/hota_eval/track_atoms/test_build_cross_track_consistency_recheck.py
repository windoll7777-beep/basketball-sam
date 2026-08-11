from __future__ import annotations

from build_cross_track_consistency_recheck import find_consistency_conflicts


def _private(review_id: str, left: str, right: str) -> dict:
    return {
        "game": "test3",
        "left_component_id": left,
        "review_id": review_id,
        "right_component_id": right,
    }


def _decision(review_id: str, label: str) -> dict:
    return {"label": label, "review_id": review_id}


def test_same_closure_with_hard_negative_selects_every_same_edge() -> None:
    private = [
        _private("r1", "a", "b"),
        _private("r2", "a", "c"),
        _private("r3", "c", "d"),
    ]
    decisions = [
        _decision("r1", "same_identity"),
        _decision("r2", "same_identity"),
        _decision("r3", "uncertain"),
    ]
    hard = [
        {
            "game": "test3",
            "left_component_id": "b",
            "right_component_id": "c",
        }
    ]
    report = find_consistency_conflicts(private, decisions, hard)
    assert report["conflicting_closures"] == 1
    assert report["recheck_review_ids"] == ["r1", "r2"]
    assert report["conflicted_closure_size_histogram"] == {"3": 1}
    assert report["conflicts"][0]["kind"] == "derived_same_frame_hard_negative"


def test_reviewed_different_inside_same_closure_is_a_conflict() -> None:
    private = [
        _private("r1", "a", "b"),
        _private("r2", "b", "c"),
        _private("r3", "a", "c"),
    ]
    decisions = [
        _decision("r1", "same_identity"),
        _decision("r2", "same_identity"),
        _decision("r3", "different_identity"),
    ]
    report = find_consistency_conflicts(private, decisions, [])
    assert report["conflicting_closures"] == 1
    assert report["recheck_review_ids"] == ["r1", "r2"]
    assert report["conflicts"][0]["negative_review_id"] == "r3"


def test_consistent_review_needs_no_recheck() -> None:
    private = [_private("r1", "a", "b"), _private("r2", "a", "c")]
    decisions = [
        _decision("r1", "same_identity"),
        _decision("r2", "different_identity"),
    ]
    report = find_consistency_conflicts(private, decisions, [])
    assert report["conflicting_closures"] == 0
    assert report["recheck_review_ids"] == []
    assert report["conflicts"] == []
