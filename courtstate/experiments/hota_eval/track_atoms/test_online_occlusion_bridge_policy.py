from online_occlusion_bridge_policy import OnlineOcclusionBridgePolicy, PlayerObservation


def _player(track_id: int, bbox: tuple[float, float, float, float]) -> PlayerObservation:
    return PlayerObservation(track_id=track_id, bbox=bbox)


def test_repeated_overlap_then_tracker_loss_emits_bounded_request() -> None:
    policy = OnlineOcclusionBridgePolicy(frames_before=2, frames_after=4)
    rows = [_player(1, (0, 0, 10, 20)), _player(2, (5, 0, 15, 20))]
    assert policy.update(8, rows) == []
    assert policy.update(9, rows) == []
    assert policy.update(10, rows) == []
    requests = policy.update(11, rows[:1])
    assert len(requests) == 1
    assert requests[0].seed_frame == 10
    assert requests[0].start_frame == 8 and requests[0].end_frame == 15
    assert requests[0].affected_track_ids == (1, 2)
    assert requests[0].identity_assignment_allowed is False
    assert requests[0].advisory_only is True
    assert requests[0].reason == "tracker_loss_after_overlap"


def test_single_frame_contact_does_not_run_sam2() -> None:
    policy = OnlineOcclusionBridgePolicy()
    overlap = [_player(1, (0, 0, 10, 20)), _player(2, (5, 0, 15, 20))]
    separate = [_player(1, (0, 0, 10, 20)), _player(2, (20, 0, 30, 20))]
    assert policy.update(0, overlap) == []
    assert policy.update(1, separate) == []
    assert policy.update(2, overlap) == []


def test_ten_players_and_extra_unassigned_detection_do_not_force_identity() -> None:
    policy = OnlineOcclusionBridgePolicy()
    ten = [_player(index, (index * 20, 0, index * 20 + 10, 20)) for index in range(10)]
    assert policy.update(0, ten) == []
    # A detector may also return a referee/duplicate.  It remains an observation;
    # exceeding ten must not cause a player identity to be invented or discarded.
    assert policy.update(1, ten + [_player(10, (220, 0, 230, 20))]) == []


def test_anonymous_track_ids_do_not_grant_merge_permission() -> None:
    policy = OnlineOcclusionBridgePolicy(minimum_repeat_frames=2)
    rows = [
        PlayerObservation(1, (0, 0, 10, 20)),
        PlayerObservation(2, (5, 0, 15, 20)),
    ]
    assert policy.update(0, rows) == []
    assert policy.update(1, rows) == []
    request = policy.update(2, rows[:1])[0]
    assert request.affected_track_ids == (1, 2)
    assert request.identity_assignment_allowed is False


def test_active_track_is_not_scheduled_into_overlapping_gpu_window() -> None:
    policy = OnlineOcclusionBridgePolicy(minimum_repeat_frames=2, frames_before=1, frames_after=4)
    first = [_player(1, (0, 0, 10, 20)), _player(2, (5, 0, 15, 20))]
    second = [_player(1, (0, 0, 10, 20)), _player(3, (5, 0, 15, 20))]
    assert policy.update(0, first) == []
    assert policy.update(1, first) == []
    assert len(policy.update(2, first[:1])) == 1
    assert policy.update(3, second) == []
    assert policy.update(4, second) == []


def test_appearance_conflict_after_overlap_can_trigger_without_track_loss() -> None:
    policy = OnlineOcclusionBridgePolicy(minimum_repeat_frames=2)
    rows = [_player(1, (0, 0, 10, 20)), _player(2, (5, 0, 15, 20))]
    assert policy.update(0, rows) == []
    assert policy.update(1, rows) == []
    request = policy.update(2, rows, appearance_conflict_track_ids=frozenset({1}))[0]
    assert request.reason == "identity_conflict_after_overlap"
