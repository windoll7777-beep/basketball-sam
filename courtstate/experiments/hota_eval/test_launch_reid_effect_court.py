"""Tests for the resource-limited R8 court launcher command contract."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from launch_reid_effect_court import build_command


def arguments(**overrides) -> argparse.Namespace:
    values = {
        "cpu_cores": "0-3",
        "nice": 10,
        "python": Path("/venv/bin/python"),
        "script": Path("/repo/court_project_tracklets.py"),
        "sample_frames": 5,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def t_command_pins_cpu_and_low_priority_without_shell() -> None:
    command = build_command(arguments())
    assert command == [
        "taskset",
        "-c",
        "0-3",
        "nice",
        "-n",
        "10",
        "/venv/bin/python",
        "/repo/court_project_tracklets.py",
    ]


def t_invalid_nice_is_rejected() -> None:
    try:
        build_command(arguments(nice=20))
    except ValueError as error:
        assert "--nice" in str(error)
    else:
        raise AssertionError("invalid nice value was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        try:
            test()
            print(f"[OK] {test.__name__}", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {test.__name__}: {error}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
