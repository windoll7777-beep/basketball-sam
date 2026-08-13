import numpy as np
import pytest

from sam2_visible_seed_policy import deduplicate_visible_masks


def test_duplicate_visible_seed_is_rejected() -> None:
    first = np.zeros((20, 20), dtype=bool); first[2:12, 2:12] = True
    duplicate = np.zeros((20, 20), dtype=bool); duplicate[2:12, 2:12] = True
    separate = np.zeros((20, 20), dtype=bool); separate[2:12, 14:19] = True
    kept, rejected = deduplicate_visible_masks([first, duplicate, separate], [0.9, 0.8, 0.7])
    assert kept == [0, 2]
    assert rejected == [{"index": 1, "reason": "duplicate_seed_same_person", "duplicate_of": 0, "iou": 1.0, "minimum_area_containment": 1.0}]


def test_partial_overlap_keeps_two_people() -> None:
    first = np.zeros((20, 20), dtype=bool); first[2:14, 2:10] = True
    second = np.zeros((20, 20), dtype=bool); second[2:14, 8:16] = True
    assert deduplicate_visible_masks([first, second], [0.9, 0.8])[0] == [0, 1]


def test_empty_mask_fails_closed() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        deduplicate_visible_masks([np.zeros((2, 2), dtype=bool)], [1.0])
