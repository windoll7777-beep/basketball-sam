import pytest

from aggregate_anonymous_risk_events import RiskEvent
from batch_sam2_risk_events import batch_sam2_events


def event(start, end, tracks, *, required=True):
    return RiskEvent(start, end, tuple(tracks), ("possible_id_swap",), required)


def test_overlapping_different_people_share_one_multi_object_run() -> None:
    batches = batch_sam2_events([event(10, 24, [2]), event(18, 30, [3, 4])])
    assert len(batches) == 1
    assert batches[0].start_frame == 10 and batches[0].end_frame == 30
    assert batches[0].track_ids == (2, 3, 4)
    assert batches[0].source_event_count == 2


def test_chain_does_not_expand_beyond_maximum_window() -> None:
    batches = batch_sam2_events(
        [event(0, 15, [1]), event(12, 27, [2]), event(24, 39, [3])],
        maximum_window_frames=30,
    )
    assert [(batch.start_frame, batch.end_frame) for batch in batches] == [(0, 27), (24, 39)]


def test_object_limit_prevents_oversized_batch() -> None:
    batches = batch_sam2_events(
        [event(0, 10, [1, 2]), event(5, 15, [3, 4])],
        maximum_objects=3,
    )
    assert len(batches) == 2


def test_non_sam_event_is_not_scheduled() -> None:
    assert batch_sam2_events([event(0, 10, [1], required=False)]) == []


def test_single_oversized_event_fails_closed() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        batch_sam2_events([event(0, 50, [1])], maximum_window_frames=30)
