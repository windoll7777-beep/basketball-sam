"""Unit tests for join_court_coordinates.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from join_court_coordinates import (
    CourtJoinError,
    build_court_enriched_package,
    join_court_to_tracklets,
)


def _tracklet(shot=0, tid=1, frame=0, **kw) -> dict:
    base = {"shot_id": shot, "tracklet_id": tid, "frame_idx": frame,
            "cls": "player", "x1": 10, "y1": 10, "x2": 50, "y2": 150,
            "court_x": None, "court_y": None}
    base.update(kw)
    return base


def test_join_fills_inside_coordinates_and_keeps_outside_explicit() -> None:
    tracklets = [_tracklet(frame=0), _tracklet(frame=1)]
    court = [
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 0,
         "court_x": "100.5", "court_y": "200.0", "court_region": "inside", "global_id": "1"},
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 1,
         "court_x": "None", "court_y": "None", "court_region": "outside", "global_id": "1"},
    ]
    h = [{"shot_id": 0, "n_keypoints": 45, "n_sampled": 6, "ref_frame": 0, "H": []}]
    out = join_court_to_tracklets(tracklets=tracklets, court_rows=court, court_h=h)
    assert out[0]["court_x"] == 100.5 and out[0]["court_y"] == 200.0
    assert out[0]["court_region"] == "inside"
    assert out[1]["court_x"] is None and out[1]["court_y"] is None
    assert out[1]["court_region"] == "outside"  # explicit, not confused with missing
    assert out[0]["court_h_n_keypoints"] == 45


def test_join_fails_closed_on_missing_court_match() -> None:
    tracklets = [_tracklet(frame=0), _tracklet(frame=99)]  # 99 has no court row
    court = [{"shot_id": 0, "tracklet_id": 1, "frame_idx": 0,
              "court_x": "1", "court_y": "2", "court_region": "inside", "global_id": "1"}]
    h = [{"shot_id": 0, "n_keypoints": 1, "n_sampled": 1, "ref_frame": 0, "H": []}]
    with pytest.raises(CourtJoinError, match="no court match"):
        join_court_to_tracklets(tracklets=tracklets, court_rows=court, court_h=h)


def test_join_rejects_duplicate_court_rows() -> None:
    tracklets = [_tracklet(frame=0)]
    court = [
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 0, "court_x": "1", "court_y": "2", "court_region": "inside", "global_id": "1"},
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 0, "court_x": "3", "court_y": "4", "court_region": "inside", "global_id": "1"},
    ]
    with pytest.raises(CourtJoinError, match="duplicate court row"):
        join_court_to_tracklets(tracklets=tracklets, court_rows=court, court_h=[])


def test_join_rejects_sealed_test10() -> None:
    with pytest.raises(CourtJoinError, match="sealed test10"):
        build_court_enriched_package(
            tracklets_path=Path("/dev/null"), court_tracks_path=Path("/dev/null"),
            court_h_path=Path("/dev/null"), output_dir=Path("/tmp/x"), game="test10",
        )


def test_build_package_writes_manifest_and_rejects_overwrite(tmp_path: Path) -> None:
    from detect_track_atom_boundaries import sha256_file

    tk = tmp_path / "tk.jsonl"
    tk.write_text(json.dumps(_tracklet(frame=0)) + "\n", encoding="utf-8")
    ct = tmp_path / "ct.jsonl"
    ct.write_text(json.dumps({"shot_id": 0, "tracklet_id": 1, "frame_idx": 0,
                              "court_x": "5", "court_y": "6", "court_region": "inside", "global_id": "1"}) + "\n", encoding="utf-8")
    ch = tmp_path / "ch.jsonl"
    ch.write_text(json.dumps({"shot_id": 0, "n_keypoints": 7, "n_sampled": 2, "ref_frame": 0, "H": []}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    manifest = build_court_enriched_package(
        tracklets_path=tk, court_tracks_path=ct, court_h_path=ch, output_dir=out, game="test9",
    )
    assert manifest["court_region_counts"] == {"inside": 1, "outside": 0}
    assert manifest["test10_opened"] is False
    assert manifest["advisory_only"] is True
    assert (out / "tracklets_court.jsonl").is_file()
    # Overwrite rejected.
    with pytest.raises(FileExistsError):
        build_court_enriched_package(
            tracklets_path=tk, court_tracks_path=ct, court_h_path=ch, output_dir=out, game="test9",
        )
