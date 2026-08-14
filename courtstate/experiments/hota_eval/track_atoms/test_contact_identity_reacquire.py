import numpy as np

from contact_identity_reacquire import (
    IdentityMemory,
    boxes_are_separate,
    reacquire_pair,
    score_candidate,
)


def _desc(peak: int) -> np.ndarray:
    value = np.zeros(16, dtype=np.float32)
    value[peak] = 1.0
    return value


def _memory(name: str, peak: int, box: tuple[float, float, float, float]) -> IdentityMemory:
    return IdentityMemory(name, _desc(peak), box, 150, box[3] - box[1])


def test_separate_boxes_are_detected_before_contact() -> None:
    assert boxes_are_separate((400, 290, 470, 460), (500, 270, 560, 470)) is True
    assert boxes_are_separate((500, 270, 560, 470), (505, 280, 555, 460)) is False


def test_pair_assigns_each_identity_to_matching_appearance() -> None:
    left = _memory("P03", 0, (420, 290, 485, 465))
    right = _memory("P01", 8, (500, 270, 555, 470))
    left_box, right_box = (410.0, 300.0, 475.0, 475.0), (505.0, 275.0, 560.0, 475.0)
    p03, p01 = reacquire_pair(
        left,
        right,
        [(left_box, _desc(0)), (right_box, _desc(8))],
        frame_idx=175,
    )
    assert p03.status == "reacquired" and p03.bbox == left_box
    assert p01.status == "reacquired" and p01.bbox == right_box


def test_single_candidate_does_not_get_both_identities() -> None:
    left = _memory("P03", 0, (420, 290, 485, 465))
    right = _memory("P01", 8, (500, 270, 555, 470))
    p03, p01 = reacquire_pair(left, right, [((505.0, 275.0, 560.0, 475.0), _desc(8))], frame_idx=175)
    assert {p03.status, p01.status} == {"reacquired", "pending"}
    assert sum(row.bbox is not None for row in (p03, p01)) == 1


def test_weak_margin_stays_unassigned() -> None:
    left = _memory("P03", 0, (420, 290, 485, 465))
    right = _memory("P01", 8, (500, 270, 555, 470))
    mixed = _desc(0) * 0.5 + _desc(8) * 0.5
    p03, p01 = reacquire_pair(left, right, [((430.0, 300.0, 495.0, 470.0), mixed)], frame_idx=175)
    assert p03.bbox is None and p01.bbox is None
