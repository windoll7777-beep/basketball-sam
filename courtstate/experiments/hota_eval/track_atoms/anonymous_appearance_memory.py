"""Fail-closed multi-frame appearance memory for anonymous track segments."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from detect_track_atom_boundaries import appearance_distance


@dataclass(frozen=True)
class AppearanceAssessment:
    status: str
    distance: float | None
    reference_samples: int
    memory_updated: bool


@dataclass
class AnonymousAppearanceMemory:
    """Keep only clean descriptors and flag changes without assigning identity."""

    minimum_reference_samples: int = 5
    maximum_samples: int = 12
    change_threshold: float = 0.45
    _samples: deque[np.ndarray] = field(default_factory=deque, init=False)

    def __post_init__(self) -> None:
        if self.minimum_reference_samples < 2 or self.maximum_samples < self.minimum_reference_samples:
            raise ValueError("invalid appearance memory sample limits")
        if not 0.0 < self.change_threshold <= 1.0:
            raise ValueError("change_threshold must be in (0,1]")

    def reference(self) -> np.ndarray | None:
        if len(self._samples) < self.minimum_reference_samples:
            return None
        value = np.median(np.stack(tuple(self._samples)), axis=0)
        total = float(value.sum())
        return value / total if total > 0 else value

    def assess(self, descriptor: np.ndarray | None, *, clean: bool) -> AppearanceAssessment:
        if descriptor is None:
            return AppearanceAssessment("unavailable", None, len(self._samples), False)
        reference = self.reference()
        distance = appearance_distance(reference, descriptor) if reference is not None else None
        if not clean:
            return AppearanceAssessment("frozen_contaminated", distance, len(self._samples), False)
        if distance is not None and distance >= self.change_threshold:
            # Never teach a suspected switched person into the old memory.
            return AppearanceAssessment("appearance_conflict", distance, len(self._samples), False)
        self._samples.append(np.asarray(descriptor, dtype=np.float32).copy())
        while len(self._samples) > self.maximum_samples:
            self._samples.popleft()
        return AppearanceAssessment(
            "warming" if self.reference() is None else "stable",
            distance,
            len(self._samples),
            True,
        )

