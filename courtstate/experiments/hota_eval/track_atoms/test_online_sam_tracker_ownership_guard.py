from online_sam_tracker_ownership_guard import OnlineSamTrackerOwnershipGuard, SamTrackerObservation


BOX4 = (10, 10, 30, 50)
BOX20 = (50, 10, 70, 50)


def observation(tracklet_id, iou, *, tracker_box=BOX4):
    return SamTrackerObservation(3, tracklet_id, iou, BOX20, tracker_box)


def test_matching_registered_tracker_accepts_sam_mask() -> None:
    guard = OnlineSamTrackerOwnershipGuard(); guard.register(3, 4, 4)
    decision = guard.update(140, [observation(4, .8)])[0]
    assert decision.status == "sam_mask_accepted"
    assert decision.output_source == "sam_mask"
    assert decision.memory_update_allowed is True


def test_wrong_tracker_is_rejected_on_first_frame_and_never_transfers_identity() -> None:
    guard = OnlineSamTrackerOwnershipGuard(); guard.register(3, 4, 4)
    decision = guard.update(141, [observation(20, .7)])[0]
    assert decision.status == "sam_conflict_pending"
    assert decision.output_bbox == BOX4
    assert decision.output_source == "tracker_fallback"
    assert decision.identity_transfer_allowed is False
    assert decision.memory_update_allowed is False


def test_persistent_wrong_tracker_requests_reseed_without_changing_owner() -> None:
    guard = OnlineSamTrackerOwnershipGuard(persistent_conflict_frames=3); guard.register(3, 4, 4)
    guard.update(141, [observation(20, .7)])
    guard.update(142, [observation(20, .7)])
    decision = guard.update(143, [observation(20, .7)])[0]
    assert decision.status == "sam_path_rejected"
    assert decision.expected_tracklet_id == 4
    assert decision.observed_tracklet_id == 20
    assert decision.request_sam_reseed is True


def test_sam_returning_to_expected_tracker_recovers_immediately() -> None:
    guard = OnlineSamTrackerOwnershipGuard(); guard.register(3, 4, 4)
    guard.update(141, [observation(20, .7)])
    decision = guard.update(142, [observation(4, .8)])[0]
    assert decision.status == "sam_mask_accepted"
    assert decision.conflict_streak == 0


def test_rejected_path_stays_rejected_through_low_iou_until_expected_owner_returns() -> None:
    guard = OnlineSamTrackerOwnershipGuard(persistent_conflict_frames=2); guard.register(3, 4, 4)
    guard.update(141, [observation(20, .7)])
    guard.update(142, [observation(20, .7)])
    rejected = guard.update(143, [observation(20, .2)])[0]
    assert rejected.status == "sam_path_rejected"
    assert rejected.request_sam_reseed is False
    recovered = guard.update(144, [observation(4, .8)])[0]
    assert recovered.status == "sam_mask_accepted"


def test_missing_expected_tracker_keeps_identity_dormant_not_on_neighbor() -> None:
    guard = OnlineSamTrackerOwnershipGuard(persistent_conflict_frames=2); guard.register(3, 4, 4)
    guard.update(141, [observation(20, .7, tracker_box=None)])
    decision = guard.update(142, [observation(20, .7, tracker_box=None)])[0]
    assert decision.status == "dormant_reseed_required"
    assert decision.output_bbox is None
    assert decision.identity_transfer_allowed is False


def test_recent_expected_tracker_is_predicted_when_detector_temporarily_misses() -> None:
    guard = OnlineSamTrackerOwnershipGuard(persistent_conflict_frames=2); guard.register(3, 4, 4)
    guard.update(140, [observation(4, .8, tracker_box=BOX4)])
    decision = guard.update(141, [observation(20, .7, tracker_box=None)])[0]
    assert decision.status == "sam_conflict_pending"
    assert decision.output_source == "tracker_prediction_pending"
    assert decision.output_bbox == BOX4
    assert decision.memory_update_allowed is False


def test_repeated_unverified_frames_request_reseed_before_identity_is_lost() -> None:
    guard = OnlineSamTrackerOwnershipGuard(persistent_conflict_frames=3); guard.register(3, 4, 4)
    guard.update(140, [observation(4, .8, tracker_box=BOX4)])
    guard.update(141, [observation(None, 0, tracker_box=None)])
    guard.update(142, [observation(None, 0, tracker_box=None)])
    decision = guard.update(143, [observation(None, 0, tracker_box=None)])[0]
    assert decision.output_source == "tracker_prediction_pending"
    assert decision.request_sam_reseed is True
    assert decision.identity_transfer_allowed is False


def test_prebootstrap_reverse_frames_cannot_trigger_or_update_identity() -> None:
    guard = OnlineSamTrackerOwnershipGuard(); guard.register(3, 4, 4, activation_frame=100)
    decision = guard.update(90, [observation(20, .9)])[0]
    assert decision.status == "prebootstrap_advisory"
    assert decision.output_bbox is None
    assert decision.request_sam_reseed is False
    assert decision.memory_update_allowed is False


def test_one_conflict_episode_emits_only_one_reseed_request() -> None:
    guard = OnlineSamTrackerOwnershipGuard(persistent_conflict_frames=2); guard.register(3, 4, 4)
    assert guard.update(1, [observation(20, .8)])[0].request_sam_reseed is False
    assert guard.update(2, [observation(20, .8)])[0].request_sam_reseed is True
    assert guard.update(3, [observation(20, .8)])[0].request_sam_reseed is False
