from evaluate_occlusion_confirmation_gate import metrics


def test_metrics_keep_wrong_merge_distinct_from_missed_same() -> None:
    rows = [
        {"event_id": "a", "target_tracklet_id": 1, "label": "same_identity"},
        {"event_id": "b", "target_tracklet_id": 2, "label": "same_identity"},
        {"event_id": "c", "target_tracklet_id": 3, "label": "different_identity"},
    ]
    assert metrics(rows, {("a", 1): True, ("c", 3): True}) == {
        "correct_reacquisition": 1,
        "missed_same": 1,
        "correct_reject_different": 0,
        "wrong_merge": 1,
    }
