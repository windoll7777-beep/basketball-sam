"""Tests for materialized R9 game inputs and source-frame smoke limits."""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.modules.setdefault("cv2", types.ModuleType("cv2"))
sys.path.insert(0, str(Path(__file__).parent))

from materialize_reid_validation_game import select_game
from run_tracklets_per_shot import intersect_shot_range, tracker_environment
from run_tracker_on_detections import occluboost_recovery_switches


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
