"""Visible-part descriptors and conservative anonymous appearance consensus."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from anonymous_appearance_memory import AnonymousAppearanceMemory
from detect_track_atom_boundaries import appearance_distance


PART_RANGES = {"head": (0.02, 0.24), "torso": (0.18, 0.58), "lower": (0.55, 0.96)}


def part_match_distance(
    references: dict[str, np.ndarray | None],
    candidate: dict[str, np.ndarray | None],
    *,
    minimum_parts: int = 2,
) -> float | None:
    distances = [
        appearance_distance(references.get(part), candidate.get(part))
        for part in PART_RANGES
        if references.get(part) is not None and candidate.get(part) is not None
    ]
    values = [float(value) for value in distances if value is not None]
    return float(np.median(values)) if len(values) >= minimum_parts else None


def two_track_assignment_margin(
    left_references: dict[str, np.ndarray | None],
    right_references: dict[str, np.ndarray | None],
    left_candidate: dict[str, np.ndarray | None],
    right_candidate: dict[str, np.ndarray | None],
) -> tuple[str, float] | None:
    """Compare keep vs swap; positive margin means the returned layout wins."""
    ll = part_match_distance(left_references, left_candidate)
    rr = part_match_distance(right_references, right_candidate)
    lr = part_match_distance(left_references, right_candidate)
    rl = part_match_distance(right_references, left_candidate)
    if any(value is None for value in (ll, rr, lr, rl)):
        return None
    keep, swap = float(ll + rr), float(lr + rl)  # type: ignore[operator]
    return ("keep", swap - keep) if keep <= swap else ("swap", keep - swap)


def visible_part_descriptors(
    image: np.ndarray,
    bbox: tuple[float, float, float, float],
    mask: np.ndarray | None = None,
    *,
    minimum_pixels: int = 96,
) -> dict[str, np.ndarray | None]:
    """Return normalized HSV histograms for sufficiently visible body parts."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (
        max(0, min(width, int(round(bbox[0])))),
        max(0, min(height, int(round(bbox[1])))),
        max(0, min(width, int(round(bbox[2])))),
        max(0, min(height, int(round(bbox[3])))),
    )
    if x2 - x1 < 8 or y2 - y1 < 16:
        return {part: None for part in PART_RANGES}
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    box_height = y2 - y1
    result = {}
    for part, (top, bottom) in PART_RANGES.items():
        py1, py2 = y1 + round(top * box_height), y1 + round(bottom * box_height)
        pixels = hsv[py1:py2, x1:x2]
        selected = None if mask is None else mask[py1:py2, x1:x2]
        if selected is not None:
            if selected.shape != pixels.shape[:2] or int(selected.sum()) < minimum_pixels:
                result[part] = None; continue
            values = pixels[selected.astype(bool)]
        else:
            values = pixels.reshape(-1, 3)
        if len(values) < minimum_pixels:
            result[part] = None; continue
        histogram = cv2.calcHist([values.reshape(-1, 1, 3)], [0, 1], None, [12, 8], [0, 180, 0, 256]).reshape(-1)
        total = float(histogram.sum())
        result[part] = histogram / total if total > 0 else None
    return result


@dataclass(frozen=True)
class PartConsensus:
    status: str
    conflicting_parts: tuple[str, ...]
    available_parts: tuple[str, ...]
    memory_updated: bool


@dataclass
class AnonymousPartAppearance:
    minimum_conflicting_parts: int = 2
    consecutive_conflicts: int = 3
    change_threshold: float = 0.45
    _memories: dict[str, AnonymousAppearanceMemory] = field(init=False)
    _conflict_streak: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.minimum_conflicting_parts < 1 or self.consecutive_conflicts < 1:
            raise ValueError("invalid part consensus parameters")
        self._memories = {
            part: AnonymousAppearanceMemory(change_threshold=self.change_threshold)
            for part in PART_RANGES
        }

    def assess(self, descriptors: dict[str, np.ndarray | None], *, clean: bool) -> PartConsensus:
        assessments = {part: self._memories[part].assess(descriptors.get(part), clean=clean) for part in PART_RANGES}
        available = tuple(part for part, value in assessments.items() if value.status != "unavailable")
        conflicts = tuple(part for part, value in assessments.items() if value.status == "appearance_conflict")
        enough = len(conflicts) >= self.minimum_conflicting_parts
        self._conflict_streak = self._conflict_streak + 1 if enough else 0
        if not clean:
            status = "frozen_contaminated"
        elif self._conflict_streak >= self.consecutive_conflicts:
            status = "appearance_conflict"
        elif enough:
            status = "conflict_warming"
        elif any(value.status == "stable" for value in assessments.values()):
            status = "stable"
        else:
            status = "warming_or_unavailable"
        return PartConsensus(status, conflicts, available, any(value.memory_updated for value in assessments.values()))

    def references(self) -> dict[str, np.ndarray | None]:
        return {part: memory.reference() for part, memory in self._memories.items()}
