"""Tests for overlap jump-event review material builder."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build_overlap_jump_review import (
    assert_blind,
    build_frame_index,
    pick_side,
    render_page,
    review_id_for,
)


def row(frame: int, track: int, box: tuple[int, int, int, int]) -> dict:
    return {
        "shot_id": 0,
        "frame_idx": frame,
        "tracklet_id": track,
        "obj_id": track,
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
    }


def t_pick_prefers_clean_rows_over_crowded_nearest() -> None:
    target = [row(0, 1, (0, 0, 10, 20)), row(1, 1, (100, 100, 110, 120))]
    crowded_other = row(1, 2, (102, 102, 112, 122))
    rows = target + [crowded_other, row(2, 1, (200, 200, 210, 220))]
    by_frame = build_frame_index(rows)
    ordered = [rows[1], rows[0], rows[3]]
    picked, fallback = pick_side(ordered, 2, by_frame, 0.25, 15)
    assert [item["frame_idx"] for item, _ in picked] == [0, 2]
    assert fallback is False


def t_pick_fills_nearest_when_clean_scarce() -> None:
    rows = [row(0, 1, (0, 0, 10, 20)), row(0, 2, (1, 1, 11, 21)), row(1, 1, (30, 0, 40, 20)), row(1, 2, (31, 1, 41, 21))]
    by_frame = build_frame_index(rows)
    picked, fallback = pick_side([rows[0], rows[2]], 2, by_frame, 0.25, 15)
    assert len(picked) == 2
    assert fallback is True
    assert all(not clean for _, clean in picked)


def t_blind_guard_rejects_metadata_leak() -> None:
    blind = [{"review_id": "ev-1", "review_order": 1, "evidence": [{"side": "left", "path": "crops/ev-1/left_01.jpg"}], "label": None}]
    try:
        assert_blind(blind, "<html>tracklet_id=7</html>")
    except AssertionError:
        return
    raise AssertionError("expected blind guard to reject tracklet metadata")


def t_render_page_keeps_blind_contract() -> None:
    blind = [
        {
            "review_id": "ev-abcdef0123456789",
            "review_order": 1,
            "evidence": [{"side": "left", "path": "crops/ev-abcdef0123456789/left_01.jpg"}],
            "label": None,
            "reviewer": None,
            "review_seconds": None,
            "notes": "",
        }
    ]
    page = render_page(blind, "0" * 64)
    assert_blind(blind, page)
    assert "Case 1" in page and "r9evlabels:" in page


def t_review_id_is_deterministic_and_event_scoped() -> None:
    first = review_id_for("a" * 64, 1, 19, 30)
    assert first == review_id_for("a" * 64, 1, 19, 30)
    assert first != review_id_for("a" * 64, 1, 19, 31)
    assert first.startswith("ev-")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
