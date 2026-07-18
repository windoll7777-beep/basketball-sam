"""Tests for the frozen detection clip coordinate contract."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build_reid_effect_detection_clips import parse_clip, slice_rows


def t_slice_preserves_source_and_rebases_video_frame() -> None:
    rows = [
        {"frame_idx": 383, "cls": "player"},
        {"frame_idx": 384, "cls": "player"},
        {"frame_idx": 483, "cls": "ball"},
        {"frame_idx": 484, "cls": "referee"},
    ]
    sliced = slice_rows(rows, 384, 483)
    assert [row["frame_idx"] for row in sliced] == [0, 99]
    assert [row["source_frame_idx"] for row in sliced] == [384, 483]
    assert [row["cls"] for row in sliced] == ["player", "ball"]


def t_clip_spec_is_explicit() -> None:
    assert parse_clip("clip2:384:483:/data/clip2.mp4") == (
        "clip2",
        384,
        483,
        Path("/data/clip2.mp4"),
    )


def t_invalid_clip_spec_is_rejected() -> None:
    try:
        parse_clip("clip2:483:384:/data/clip2.mp4")
    except ValueError as error:
        assert "invalid --clip range" in str(error)
    else:
        raise AssertionError("invalid clip range was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
