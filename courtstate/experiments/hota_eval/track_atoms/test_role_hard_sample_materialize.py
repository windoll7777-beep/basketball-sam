"""Unit tests for role_hard_sample_materialize (path B / strategy 4a core)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from role_hard_sample_materialize import (
    HardSampleError,
    TrackletRangePick,
    decode_frames,
    select_representative_picks,
)


def _tracklet_rows() -> list[dict]:
    # tracklet 1 spans frames 10-14 (median 12), tracklet 2 frames 11-13
    # (median 12); owner range [10, 14] should pick one frame per tracklet.
    rows = []
    for f in range(10, 15):
        rows.append(
            {"tracklet_id": "1", "frame_idx": str(f), "x1": "0", "y1": "0", "x2": "10", "y2": "20"}
        )
    for f in range(11, 14):
        rows.append(
            {"tracklet_id": "2", "frame_idx": str(f), "x1": "5", "y1": "5", "x2": "15", "y2": "25"}
        )
    # tracklet 3 outside the range — must not be picked.
    rows.append(
        {"tracklet_id": "3", "frame_idx": "100", "x1": "0", "y1": "0", "x2": "9", "y2": "9"}
    )
    return rows


def test_select_representative_picks_one_per_tracklet_in_range() -> None:
    picks = select_representative_picks(
        tracklet_rows=_tracklet_rows(),
        game="test9",
        frame_ranges=[(10, 14)],
    )
    by_tid = {p.tracklet_id: p for p in picks}
    assert set(by_tid) == {1, 2}
    # Median frame of [10..14] is frame 12; of [11..13] is frame 12.
    assert by_tid[1].frame_idx == 12
    assert by_tid[2].frame_idx == 12
    assert by_tid[1].bbox == (0, 0, 10, 20)
    assert by_tid[1].frame_range == (10, 14)


def test_select_representative_picks_rejects_test10() -> None:
    with pytest.raises(HardSampleError, match="sealed test10"):
        select_representative_picks(
            tracklet_rows=[],
            game="test10",
            frame_ranges=[(0, 10)],
        )


def test_select_representative_picks_rejects_inverted_range() -> None:
    with pytest.raises(HardSampleError, match="hi<lo"):
        select_representative_picks(
            tracklet_rows=_tracklet_rows(),
            game="test9",
            frame_ranges=[(14, 10)],
        )


def test_select_representative_picks_tracklet_in_two_ranges_yields_two_picks() -> None:
    rows = [
        {"tracklet_id": "1", "frame_idx": str(f), "x1": "0", "y1": "0", "x2": "9", "y2": "9"}
        for f in range(0, 30)
    ]
    picks = select_representative_picks(
        tracklet_rows=rows,
        game="test9",
        frame_ranges=[(0, 9), (20, 29)],
    )
    # Same tracklet in two disjoint ranges -> two picks with different ranges.
    assert len(picks) == 2
    assert {p.frame_range for p in picks} == {(0, 9), (20, 29)}


def test_decode_frames_writes_jpeg_and_returns_sha(tmp_path: Path) -> None:
    # test11.mp4 is a real, small, non-test10 video already used by the project.
    video = Path.home() / "Downloads" / "test11.mp4"
    if not video.is_file():
        pytest.skip("test11.mp4 not available locally")
    work = tmp_path / "frames"
    decoded = decode_frames(video_path=video, frame_indices=[0, 1, 2], work_dir=work)
    assert set(decoded) == {0, 1, 2}
    for frame_no, (path, sha) in decoded.items():
        assert path.is_file()
        assert path.name == f"f{frame_no:06d}.jpg"
        assert len(sha) == 64
    # Re-decoding the same frames must give byte-identical SHA (deterministic).
    work2 = tmp_path / "frames2"
    decoded2 = decode_frames(video_path=video, frame_indices=[0, 1, 2], work_dir=work2)
    assert {f: s for f, (_, s) in decoded.items()} == {
        f: s for f, (_, s) in decoded2.items()
    }


def test_decode_frames_rejects_test10_path(tmp_path: Path) -> None:
    with pytest.raises(HardSampleError, match="sealed test10"):
        decode_frames(
            video_path=Path("/tmp/test10.mp4"),
            frame_indices=[0],
            work_dir=tmp_path / "f",
        )
