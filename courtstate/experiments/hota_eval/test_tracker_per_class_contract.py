"""Tests for the evaluation-only BoxMOT class-isolation contract."""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.modules.setdefault("cv2", types.ModuleType("cv2"))
sys.path.insert(0, str(Path(__file__).parent))

from run_tracker_on_detections import class_tracking_kwargs


def t_per_class_enabled_is_explicit() -> None:
    assert class_tracking_kwargs(True, 5) == {"per_class": True, "nr_classes": 5}


def t_per_class_disabled_is_explicit() -> None:
    assert class_tracking_kwargs(False, 5) == {"per_class": False, "nr_classes": 5}


def t_invalid_class_count_is_rejected() -> None:
    try:
        class_tracking_kwargs(True, 0)
    except ValueError as error:
        assert "TRACK_NR_CLASSES" in str(error)
    else:
        raise AssertionError("invalid class count was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
