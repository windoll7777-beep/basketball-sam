"""Tests for dirty-frame trimming and pooling in fit_deterministic_identity_lr."""

from __future__ import annotations

import numpy as np

from courtstate.experiments.hota_eval.track_atoms.fit_deterministic_identity_lr import (
    errors_at,
    frame_abnormality,
    pool_side,
    to_matrix,
    trim_outlier_frames,
    tune_threshold,
)


def _row(shoe=(100.0, 140.0, 140.0), face=(60.0, 140.0, 138.0)):
    return {
        "shoe_lab": list(shoe) if shoe is not None else None,
        "face_lab": list(face) if face is not None else None,
        "knee_lab_l": [70.0, 138.0, 140.0],
        "knee_lab_r": [72.0, 139.0, 141.0],
        "skin_lab": [68.0, 141.0, 143.0],
        "upperarm_lab": [40.0, 137.0, 136.0],
        "prop_arm_torso": 1.0,
        "prop_shoulder_torso": 0.4,
        "prop_hip_shoulder": 0.7,
        "prop_leg_torso": 1.6,
    }


def test_trim_drops_intruder_frame():
    rows = [_row() for _ in range(15)]
    rows.insert(5, _row(shoe=(250.0, 200.0, 60.0), face=(200.0, 90.0, 90.0)))  # intruder
    kept, dropped = trim_outlier_frames(rows, max_drop=2, min_keep=8)
    assert dropped == [5]
    assert len(kept) == 15
    pool = pool_side(kept)
    assert np.allclose(pool["shoe_lab"], [100.0, 140.0, 140.0])


def test_trim_keeps_clean_sequence():
    rows = [_row(shoe=(100.0 + i, 140.0, 140.0)) for i in range(16)]
    kept, dropped = trim_outlier_frames(rows)
    assert dropped == []
    assert len(kept) == 16


def test_trim_respects_min_keep():
    rows = [_row() for _ in range(6)]
    rows[0] = _row(shoe=(255.0, 255.0, 255.0))
    rows[1] = _row(shoe=(250.0, 250.0, 250.0))
    kept, _ = trim_outlier_frames(rows, max_drop=2, min_keep=8)
    assert len(kept) == 6  # too few frames to drop anything


def test_pool_side_ignores_missing_fields():
    rows = [_row() for _ in range(4)] + [_row(shoe=None)]
    pool = pool_side(rows)
    assert pool["shoe_lab"] is not None
    assert np.allclose(pool["face_lab"], [60.0, 140.0, 138.0])


def test_to_matrix_imputes_nan_with_medians():
    rows = [
        {"label": "same_identity", "d_shoe": 10.0, "d_appr": 0.1},
        {"label": "different_identity", "d_shoe": float("nan"), "d_appr": 0.9},
        {"label": "different_identity", "d_shoe": 90.0, "d_appr": 0.8},
    ]
    X, y, medians = to_matrix(rows, ["d_shoe", "d_appr"])
    assert X[1, 0] == medians[0] == 50.0
    assert y.tolist() == [0, 1, 1]


def test_tune_threshold_zero_merge_min_split():
    scores = np.asarray([0.1, 0.2, 0.9, 1.0])
    y = np.asarray([0, 0, 1, 1])
    tuned = tune_threshold(scores, y)
    wm, ws = errors_at(scores, y, tuned["threshold"])
    assert wm == 0 and ws == 0
