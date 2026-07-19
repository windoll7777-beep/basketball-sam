"""Pure geometry helpers shared by tracking and ReID diagnostics."""
from __future__ import annotations


def intersection_over_area(left: list[int], right: list[int]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(1, (left[2] - left[0]) * (left[3] - left[1]))
    return intersection / area
