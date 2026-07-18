"""Synthetic tests for SAM-mask contamination evidence in the R8 recovery gate."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

cv2_stub = types.ModuleType("cv2")
sys.modules.setdefault("cv2", cv2_stub)
sys.path.insert(0, str(Path(__file__).parent))

from reid_quality_gate import intersection_over_area, mask_intersection_over_area


def t_overlapping_boxes_with_separate_instance_masks_are_clean() -> None:
    left_bbox = [0, 0, 10, 10]
    right_bbox = [5, 0, 15, 10]
    left_mask = np.zeros((10, 10), dtype=np.uint8)
    right_mask = np.zeros((10, 10), dtype=np.uint8)
    left_mask[:, :6] = 1
    right_mask[:, 5:] = 1
    assert intersection_over_area(left_bbox, right_bbox) == 0.5
    assert mask_intersection_over_area(left_bbox, left_mask, right_bbox, right_mask) == 0.0


def t_duplicate_instance_masks_are_rejected_as_overlap() -> None:
    left_bbox = [0, 0, 10, 10]
    right_bbox = [5, 0, 15, 10]
    left_mask = np.zeros((10, 10), dtype=np.uint8)
    right_mask = np.zeros((10, 10), dtype=np.uint8)
    left_mask[:, 5:] = 1
    right_mask[:, :5] = 1
    assert mask_intersection_over_area(left_bbox, left_mask, right_bbox, right_mask) == 1.0


def t_non_overlapping_masks_have_zero_ioa() -> None:
    mask = np.ones((4, 4), dtype=np.uint8)
    assert mask_intersection_over_area([0, 0, 4, 4], mask, [5, 5, 9, 9], mask) == 0.0


def t_mask_shape_mismatch_fails_closed() -> None:
    try:
        mask_intersection_over_area(
            [0, 0, 4, 4], np.ones((3, 4), dtype=np.uint8), [0, 0, 4, 4], np.ones((4, 4), dtype=np.uint8)
        )
    except ValueError as error:
        assert "shape" in str(error)
    else:
        raise AssertionError("mask/bbox shape mismatch was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
