"""Build deterministic frame-count parameters for a target video FPS."""

from __future__ import annotations

import math

REFERENCE_FPS = 25.019607843137255
REFERENCE_PARAMETERS = {
    "selection": {"window_frames": 121},
    "gap_detector": {
        "context_frames": 3,
        "gap_saturation_frames": 10,
        "min_missing_frames": 1,
    },
    "continuous_detector": {
        "context_frames": 4,
        "guard_frames": 2,
        "min_context_frames": 3,
        "separation_frames": 8,
    },
}


def _positive_rate(value: float, description: str) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{description} must be a finite positive number")
    return float(value)


def scale_span_frames(value: int, target_fps: float, reference_fps: float) -> int:
    """Scale a frame distance/duration while preserving elapsed time."""
    if not isinstance(value, int) or value < 0:
        raise ValueError("frame span must be a non-negative integer")
    target = _positive_rate(target_fps, "target_fps")
    reference = _positive_rate(reference_fps, "reference_fps")
    return int(math.floor(value * target / reference + 0.5))


def scale_sample_count(value: int, target_fps: float, reference_fps: float) -> int:
    """Scale an inclusive sample count via its N-1 elapsed frame intervals."""
    if not isinstance(value, int) or value < 1:
        raise ValueError("sample count must be a positive integer")
    return scale_span_frames(value - 1, target_fps, reference_fps) + 1


def build_time_contract(
    target_fps: float, reference_fps: float = REFERENCE_FPS
) -> dict:
    target = _positive_rate(target_fps, "target_fps")
    reference = _positive_rate(reference_fps, "reference_fps")
    reference_parameters = REFERENCE_PARAMETERS
    target_parameters = {
        "selection": {
            "window_frames": scale_sample_count(
                reference_parameters["selection"]["window_frames"],
                target,
                reference,
            )
        },
        "gap_detector": {
            "context_frames": scale_sample_count(
                reference_parameters["gap_detector"]["context_frames"],
                target,
                reference,
            ),
            "gap_saturation_frames": max(
                1,
                scale_span_frames(
                    reference_parameters["gap_detector"]["gap_saturation_frames"],
                    target,
                    reference,
                ),
            ),
            "min_missing_frames": max(
                1,
                scale_span_frames(
                    reference_parameters["gap_detector"]["min_missing_frames"],
                    target,
                    reference,
                ),
            ),
        },
        "continuous_detector": {
            "context_frames": scale_sample_count(
                reference_parameters["continuous_detector"]["context_frames"],
                target,
                reference,
            ),
            "guard_frames": scale_span_frames(
                reference_parameters["continuous_detector"]["guard_frames"],
                target,
                reference,
            ),
            "min_context_frames": scale_sample_count(
                reference_parameters["continuous_detector"]["min_context_frames"],
                target,
                reference,
            ),
            "separation_frames": scale_span_frames(
                reference_parameters["continuous_detector"]["separation_frames"],
                target,
                reference,
            ),
        },
    }
    return {
        "schema_version": 1,
        "reference_fps": reference,
        "target_fps": target,
        "scale_factor": round(target / reference, 9),
        "scaling_policy": {
            "sample_counts": "scale N-1 elapsed intervals, then add one sample",
            "span_counts": "round frame duration half-up; positive gates stay at least one",
            "unchanged": "appearance and score thresholds remain frozen",
        },
        "reference_parameters": reference_parameters,
        "target_parameters": target_parameters,
    }
