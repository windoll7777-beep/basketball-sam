from aggregate_anonymous_risk_events import RiskSignal, aggregate_risks


def test_contiguous_signals_merge_into_one_scene_group() -> None:
    events = aggregate_risks([
        RiskSignal(10, frozenset({1}), "appearance_conflict"),
        RiskSignal(11, frozenset({1, 2}), "multi_person_box"),
        RiskSignal(13, frozenset({2, 3}), "missing"),
    ], padding_before=2, padding_after=3)
    assert len(events) == 1
    assert events[0].track_ids == (1, 2, 3)
    assert events[0].start_frame == 8 and events[0].end_frame == 16
    assert events[0].sam2_required is True


def test_appearance_only_remains_advisory_without_sam2() -> None:
    event = aggregate_risks([RiskSignal(20, frozenset({4}), "appearance_conflict")])[0]
    assert event.advisory_only is True and event.sam2_required is False


def test_unmatched_detection_alone_is_visible_pending_not_sam2() -> None:
    event = aggregate_risks([RiskSignal(20, frozenset({1001}), "unmatched_detection")])[0]
    assert event.sam2_required is False


def test_missing_or_contact_alone_waits_for_cheaper_recovery_tier() -> None:
    events = aggregate_risks([
        RiskSignal(20, frozenset({1}), "missing"),
        RiskSignal(30, frozenset({2, 3}), "multi_person_box"),
    ])
    assert all(event.sam2_required is False for event in events)


def test_temporally_close_but_unrelated_players_do_not_merge() -> None:
    events = aggregate_risks([
        RiskSignal(10, frozenset({1}), "missing"), RiskSignal(11, frozenset({2}), "missing")
    ])
    assert len(events) == 2


def test_bridge_signal_merges_prior_groups_transitively() -> None:
    events = aggregate_risks([
        RiskSignal(10, frozenset({1}), "missing"), RiskSignal(10, frozenset({2}), "missing"),
        RiskSignal(11, frozenset({1, 2}), "multi_person_box"),
    ])
    assert len(events) == 1 and events[0].track_ids == (1, 2)


def test_padded_overlapping_windows_for_same_person_are_not_rerun() -> None:
    events = aggregate_risks([
        RiskSignal(10, frozenset({1}), "possible_id_swap"),
        RiskSignal(17, frozenset({1}), "possible_id_swap"),
    ], temporal_gap=1, padding_before=3, padding_after=4)
    assert len(events) == 1 and events[0].start_frame == 7 and events[0].end_frame == 21


def test_padded_window_can_merge_with_non_last_event() -> None:
    events = aggregate_risks([
        RiskSignal(10, frozenset({1}), "possible_id_swap"),
        RiskSignal(12, frozenset({2}), "missing"),
        RiskSignal(17, frozenset({1}), "possible_id_swap"),
    ], temporal_gap=1, padding_before=3, padding_after=4)
    assert len(events) == 2
    assert events[0].track_ids == (1,)
    assert events[0].start_frame == 7 and events[0].end_frame == 21
