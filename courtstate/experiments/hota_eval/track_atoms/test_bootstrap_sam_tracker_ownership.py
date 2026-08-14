from bootstrap_sam_tracker_ownership import SamTrackerBootstrapEvidence, bootstrap_sam_tracker_ownership


def evidence(sam, track, frames, iou):
    return SamTrackerBootstrapEvidence(sam, track, frames, iou)


def test_clear_one_to_one_owners_are_registered() -> None:
    result = bootstrap_sam_tracker_ownership(
        [1, 2],
        [evidence(1, 10, 8, .8), evidence(1, 20, 1, .2), evidence(2, 20, 7, .75)],
    )
    assert [(row.sam_object_id, row.tracklet_id) for row in result] == [(1, 10), (2, 20)]


def test_two_sam_objects_cannot_own_same_tracklet() -> None:
    result = bootstrap_sam_tracker_ownership(
        [1, 2],
        [evidence(1, 10, 9, .8), evidence(2, 10, 8, .8)],
    )
    assert sum(row.tracklet_id == 10 for row in result) == 1
    assert sum(row.status == "pending_insufficient_unique_owner" for row in result) == 1


def test_weak_candidate_stays_pending_instead_of_forced() -> None:
    result = bootstrap_sam_tracker_ownership([1], [evidence(1, 10, 3, .9)])
    assert result[0].tracklet_id is None
    assert result[0].identity_assignment_allowed is False


def test_invalid_duplicate_evidence_is_rejected() -> None:
    try:
        bootstrap_sam_tracker_ownership([1], [evidence(1, 10, 8, .8), evidence(1, 10, 9, .9)])
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate evidence must fail")
