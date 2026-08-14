import numpy as np

from resolve_bidirectional_sam_ownership import DirectionalMaskCandidate, resolve_bidirectional_sam_ownership


def mask(column):
    value = np.zeros((20, 60), dtype=bool); value[2:18, column : column + 8] = True
    return value


def candidate(source, column, tracker_iou):
    return DirectionalMaskCandidate(source, mask(column), tracker_iou)


def test_tracker_verified_direction_wins_over_wrong_other_direction() -> None:
    result = resolve_bidirectional_sam_ownership(candidate("forward", 40, .1), candidate("backward", 5, .8), expected_tracker_bbox=(5, 2, 13, 18))
    assert result.selected_source == "backward"
    assert result.status == "tracker_verified_single_direction"
    assert result.identity_transfer_allowed is False


def test_two_verified_consistent_masks_can_update_memory() -> None:
    result = resolve_bidirectional_sam_ownership(candidate("forward", 5, .8), candidate("backward", 5, .85), expected_tracker_bbox=(5, 2, 13, 18))
    assert result.status == "tracker_verified_bidirectional"
    assert result.memory_update_allowed is True


def test_mask_agreement_without_tracker_is_display_only() -> None:
    result = resolve_bidirectional_sam_ownership(candidate("forward", 5, None), candidate("backward", 5, None), expected_tracker_bbox=None)
    assert result.status == "directional_consensus_pending"
    assert result.memory_update_allowed is False


def test_disagreement_uses_tracker_box_not_either_mask() -> None:
    box = (20, 2, 28, 18)
    result = resolve_bidirectional_sam_ownership(candidate("forward", 5, .1), candidate("backward", 40, .1), expected_tracker_bbox=box)
    assert result.status == "tracker_box_fallback"
    assert result.bbox == box and result.mask is None


def test_disagreement_without_tracker_stays_dormant() -> None:
    result = resolve_bidirectional_sam_ownership(candidate("forward", 5, None), candidate("backward", 40, None), expected_tracker_bbox=None)
    assert result.status == "dormant_pending"
    assert result.bbox is None


def test_expected_overlap_must_beat_competing_tracker() -> None:
    forward = DirectionalMaskCandidate("forward", mask(5), .67, .80)
    backward = DirectionalMaskCandidate("backward", mask(40), .1, .75)
    box = (5, 2, 13, 18)
    result = resolve_bidirectional_sam_ownership(forward, backward, expected_tracker_bbox=box)
    assert result.status == "tracker_box_fallback"
    assert result.mask is None and result.bbox == box


def test_consensus_on_competing_tracker_stays_dormant() -> None:
    forward = DirectionalMaskCandidate("forward", mask(5), None, .8)
    backward = DirectionalMaskCandidate("backward", mask(5), None, .82)
    result = resolve_bidirectional_sam_ownership(forward, backward, expected_tracker_bbox=None)
    assert result.status == "dormant_pending"
    assert result.mask is None
