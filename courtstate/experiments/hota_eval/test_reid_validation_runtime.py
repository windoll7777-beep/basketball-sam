"""Tests for materialized R9 game inputs and source-frame smoke limits."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("cv2", types.ModuleType("cv2"))
sys.path.insert(0, str(Path(__file__).parent))

from materialize_reid_validation_game import select_game
from run_tracklets_per_shot import intersect_shot_range, tracker_environment
from run_tracker_on_detections import (
    contamination_sentinel,
    install_overlap_update_guard,
    occluboost_recovery_switches,
    overlap_contaminated_indices,
    update_tracker,
)


def t_select_game_requires_unique_id() -> None:
    manifest = {"games": [{"game_id": "a"}, {"game_id": "b"}]}
    assert select_game(manifest, "b")["game_id"] == "b"
    try:
        select_game(manifest, "missing")
    except ValueError as error:
        assert "exactly one" in str(error)
    else:
        raise AssertionError("missing game was accepted")


def t_smoke_range_preserves_source_frames() -> None:
    shot = {"start_frame": 0, "end_frame": 465}
    assert intersect_shot_range(shot, 0, 99) == (0, 99)
    assert intersect_shot_range(shot, 100, 199) == (100, 199)
    assert intersect_shot_range(shot, 500, 599) is None


def t_invalid_frame_range_is_rejected() -> None:
    try:
        intersect_shot_range({"start_frame": 0, "end_frame": 10}, 10, 9)
    except ValueError as error:
        assert "invalid" in str(error)
    else:
        raise AssertionError("invalid frame range was accepted")


def t_per_shot_reid_setting_reaches_shared_tracker_contract() -> None:
    assert tracker_environment("occluboost", True) == {
        "TRACKER": "occluboost",
        "TRACK_REID": "1",
    }
    assert tracker_environment("occluboost", False)["TRACK_REID"] == "0"


def t_online_reid_recovery_paths_can_be_ablated_independently() -> None:
    assert occluboost_recovery_switches({}) == {
        "gta_enabled": True,
        "use_second_pass": True,
    }


def t_same_class_overlap_is_marked_as_contaminated() -> None:
    detections = np.array(
        [
            [0, 0, 10, 20, 0.9, 2],
            [5, 0, 15, 20, 0.9, 2],
            [5, 0, 15, 20, 0.9, 3],
        ],
        dtype=float,
    )
    assert overlap_contaminated_indices(detections, 0.25) == {0, 1}


def t_overlap_freeze_can_be_disabled() -> None:
    detections = np.array([[0, 0, 10, 20, 0.9, 2], [0, 0, 10, 20, 0.9, 2]])
    assert overlap_contaminated_indices(detections, 0) == set()


def t_contamination_sentinel_is_finite_and_nonzero() -> None:
    sentinel = contamination_sentinel((4,), 5)
    assert np.isfinite(sentinel).all()
    assert np.linalg.norm(sentinel) == 1.0
    assert sentinel.tolist() == [0.0, 1.0, 0.0, 0.0]


def t_overlap_guard_skips_dirty_update_then_restores_method() -> None:
    class Track:
        def __init__(self) -> None:
            self.emb = np.array([1.0, 0.0])

        def update_emb(self, emb: np.ndarray, alpha: float = 0.9) -> None:
            self.emb = emb

    class Tracker:
        def __init__(self) -> None:
            self._overlap_contaminated_indices = {3}

        def _ams_update(self, track: Track, det: np.ndarray) -> None:
            pass

    tracker = Tracker()
    track = Track()
    install_overlap_update_guard(tracker)
    tracker._ams_update(track, np.array([0, 0, 1, 1, 0.9, 2, 3]))
    track.update_emb(np.array([0.0, 1.0]))
    assert track.emb.tolist() == [1.0, 0.0]
    track.update_emb(np.array([0.0, 1.0]))
    assert track.emb.tolist() == [0.0, 1.0]


def t_overlap_guard_reinitializes_untrusted_track_on_clean_update() -> None:
    class Track:
        def __init__(self) -> None:
            self.emb = np.array([1.0, 0.0])
            self._appearance_untrusted = True

        def update_emb(self, emb: np.ndarray, alpha: float = 0.9) -> None:
            raise AssertionError("clean initialization must replace EMA update")

    class Tracker:
        def __init__(self) -> None:
            self._overlap_contaminated_indices: set[int] = set()

        def _ams_update(self, track: Track, det: np.ndarray) -> None:
            pass

    tracker = Tracker()
    track = Track()
    install_overlap_update_guard(tracker)
    tracker._ams_update(track, np.array([0, 0, 1, 1, 0.9, 2, 4]))
    track.update_emb(np.array([0.0, 2.0]))
    assert track.emb.tolist() == [0.0, 1.0]
    assert track._appearance_untrusted is False


def t_overlap_drop_treats_dirty_observations_as_missing() -> None:
    class Tracker:
        with_reid = True

        def update(self, dets: np.ndarray, frame: np.ndarray) -> np.ndarray:
            self.received = dets
            return np.empty((0, 8))

    detections = np.array(
        [
            [0, 0, 10, 20, 0.9, 2],
            [5, 0, 15, 20, 0.9, 2],
            [30, 0, 40, 20, 0.9, 2],
        ],
        dtype=float,
    )
    previous_ioa = os.environ.get("VISION_REID_OVERLAP_IOA")
    previous_drop = os.environ.get("VISION_REID_OVERLAP_DROP")
    try:
        os.environ["VISION_REID_OVERLAP_IOA"] = "0.25"
        os.environ["VISION_REID_OVERLAP_DROP"] = "1"
        tracker = Tracker()
        update_tracker(tracker, detections, np.empty((1, 1, 3)))
        assert tracker.received.tolist() == [detections[2].tolist()]
    finally:
        if previous_ioa is None:
            os.environ.pop("VISION_REID_OVERLAP_IOA", None)
        else:
            os.environ["VISION_REID_OVERLAP_IOA"] = previous_ioa
        if previous_drop is None:
            os.environ.pop("VISION_REID_OVERLAP_DROP", None)
        else:
            os.environ["VISION_REID_OVERLAP_DROP"] = previous_drop
    assert occluboost_recovery_switches(
        {"VISION_GTA_ENABLED": "0", "VISION_SECOND_PASS": "0"}
    ) == {
        "gta_enabled": False,
        "use_second_pass": False,
    }


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
