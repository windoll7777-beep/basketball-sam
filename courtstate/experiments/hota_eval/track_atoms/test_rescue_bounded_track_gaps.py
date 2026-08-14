from rescue_bounded_track_gaps import Detection, predict_pending_gap, rescue_gap


def test_unique_high_confidence_detections_fill_bounded_gap() -> None:
    rescued, unavailable = rescue_gap(
        8, 0, (0, 0, 10, 20), 3, (6, 0, 16, 20),
        {1: [Detection((2, 0, 12, 20), .95)], 2: [Detection((4, 0, 14, 20), .94)]}, {},
    )
    assert [row.frame_idx for row in rescued] == [1, 2]
    assert all(row.track_id == 8 for row in rescued)
    assert unavailable == []


def test_detection_owned_by_visible_track_is_not_reused() -> None:
    box = (2, 0, 12, 20)
    rescued, unavailable = rescue_gap(8, 0, (0, 0, 10, 20), 2, (4, 0, 14, 20), {1: [Detection(box, .95)]}, {1: [box]})
    assert rescued == [] and unavailable == [1]


def test_missing_or_ambiguous_detection_stays_unavailable() -> None:
    rescued, unavailable = rescue_gap(
        5, 0, (0, 0, 10, 20), 2, (2, 0, 12, 20),
        {1: [Detection((1, 0, 11, 20), .95), Detection((1.5, 0, 11.5, 20), .94)]}, {},
    )
    assert rescued == [] and unavailable == [1]


def test_unbounded_long_gap_is_not_guessed() -> None:
    rescued, unavailable = rescue_gap(1, 0, (0, 0, 10, 20), 40, (40, 0, 50, 20), {}, {})
    assert rescued == [] and unavailable == list(range(1, 40))


def test_reviewed_bounded_gap_keeps_non_evidentiary_predictions() -> None:
    rows = predict_pending_gap("P09", 0, (0, 0, 10, 20), 4, (8, 0, 18, 20))
    assert [row.frame_idx for row in rows] == [1, 2, 3]
    assert rows[1].bbox == (4, 0, 14, 20)
    assert rows[1].confidence < rows[0].confidence
    assert all(row.status == "predicted_pending" for row in rows)
    assert not any(row.memory_update_allowed or row.identity_reassignment_allowed for row in rows)


def test_prediction_refuses_unbounded_gap() -> None:
    assert predict_pending_gap("P09", 0, (0, 0, 10, 20), 60, (8, 0, 18, 20)) == []
