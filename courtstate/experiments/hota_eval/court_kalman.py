"""Evaluation-only constant-velocity Kalman model in court coordinates.

Coordinates are centimetres and time is seconds.  The parameters are frozen in
the R8 design before fixed-GT evaluation; production tracking does not import
this module.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


FPS = 25.0
MEASUREMENT_STD_CM = 75.0
ACCELERATION_STD_CM_S2 = 600.0
INITIAL_VELOCITY_STD_CM_S = 600.0
CHI2_GATE_2D_99 = 9.210340371976184


def transition(dt: float) -> np.ndarray:
    if dt < 0:
        raise ValueError("dt must be non-negative")
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def process_covariance(dt: float) -> np.ndarray:
    """White-acceleration process covariance for state [x, y, vx, vy]."""
    if dt < 0:
        raise ValueError("dt must be non-negative")
    q = ACCELERATION_STD_CM_S2**2
    dt2, dt3, dt4 = dt * dt, dt**3, dt**4
    return q * np.array(
        [
            [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
            [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
            [dt3 / 2.0, 0.0, dt2, 0.0],
            [0.0, dt3 / 2.0, 0.0, dt2],
        ],
        dtype=float,
    )


def measurement_covariance() -> np.ndarray:
    return np.eye(2, dtype=float) * MEASUREMENT_STD_CM**2


def predict(state: np.ndarray, covariance: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    f = transition(dt)
    return f @ state, f @ covariance @ f.T + process_covariance(dt)


def filter_measurements(
    measurements: Sequence[tuple[int, float, float]], fps: float = FPS
) -> tuple[list[float], list[list[float]]]:
    """Filter ordered ``(frame, court_x, court_y)`` observations.

    Returns the terminal state and covariance as JSON-serialisable lists.
    """
    if not measurements:
        raise ValueError("at least one court measurement is required")
    if fps <= 0:
        raise ValueError("fps must be positive")
    ordered = sorted((int(frame), float(x), float(y)) for frame, x, y in measurements)
    if len({frame for frame, _, _ in ordered}) != len(ordered):
        raise ValueError("court measurements must have unique frames")

    first_frame, first_x, first_y = ordered[0]
    state = np.array([first_x, first_y, 0.0, 0.0], dtype=float)
    covariance = np.diag(
        [
            MEASUREMENT_STD_CM**2,
            MEASUREMENT_STD_CM**2,
            INITIAL_VELOCITY_STD_CM_S**2,
            INITIAL_VELOCITY_STD_CM_S**2,
        ]
    )
    h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
    identity = np.eye(4, dtype=float)
    r = measurement_covariance()
    previous_frame = first_frame

    for frame, x, y in ordered[1:]:
        dt = (frame - previous_frame) / fps
        if dt <= 0:
            raise ValueError("court measurement frames must be strictly increasing")
        state, covariance = predict(state, covariance, dt)
        innovation = np.array([x, y], dtype=float) - h @ state
        innovation_covariance = h @ covariance @ h.T + r
        gain = covariance @ h.T @ np.linalg.inv(innovation_covariance)
        state = state + gain @ innovation
        # Joseph form is stable and preserves a positive semi-definite P.
        residual = identity - gain @ h
        covariance = residual @ covariance @ residual.T + gain @ r @ gain.T
        covariance = (covariance + covariance.T) / 2.0
        previous_frame = frame

    return state.tolist(), covariance.tolist()


def innovation_statistics(
    state: Sequence[float],
    covariance: Sequence[Sequence[float]],
    target_x: float,
    target_y: float,
    dt: float,
) -> dict[str, float | list[float]]:
    """Predict to a candidate and return its 2-D Mahalanobis innovation."""
    state_array = np.asarray(state, dtype=float)
    covariance_array = np.asarray(covariance, dtype=float)
    if state_array.shape != (4,) or covariance_array.shape != (4, 4):
        raise ValueError("Kalman state/covariance shape mismatch")
    predicted_state, predicted_covariance = predict(state_array, covariance_array, dt)
    predicted_xy = predicted_state[:2]
    innovation = np.array([float(target_x), float(target_y)], dtype=float) - predicted_xy
    innovation_covariance = predicted_covariance[:2, :2] + measurement_covariance()
    mahalanobis_sq = float(innovation.T @ np.linalg.solve(innovation_covariance, innovation))
    return {
        "predicted_xy": predicted_xy.tolist(),
        "innovation_xy": innovation.tolist(),
        "innovation_covariance": innovation_covariance.tolist(),
        "mahalanobis_sq": mahalanobis_sq,
    }
