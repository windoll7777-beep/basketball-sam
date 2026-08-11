"""Unit tests for join_court_coordinates.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from join_court_coordinates import (
    CourtJoinError,
    build_court_enriched_package,
    build_v46_court_enriched_package,
    join_court_to_tracklets,
    project_tracklets_with_v46_h,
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


def _translation_h(tx: float = 0.0, ty: float = 0.0) -> list[list[float]]:
    return [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]]


def test_v46_projection_uses_exact_frame_and_preserves_source() -> None:
    tracklets = [_tracklet(frame=2, x1=100, x2=120, y2=200)]
    h_rows = [
        {"frame_idx": 2, "H": _translation_h(), "h_source": "flowed",
         "inliers": 0, "reprojection_err_px": None},
    ]
    out = project_tracklets_with_v46_h(tracklets=tracklets, h_rows=h_rows)
    assert out[0]["court_x"] == 110.0
    assert out[0]["court_y"] == 200.0
    assert out[0]["court_region"] == "inside"
    assert out[0]["h_source"] == "flowed"


def test_v46_projection_keeps_unavailable_unknown() -> None:
    tracklets = [_tracklet(frame=3)]
    h_rows = [{"frame_idx": 3, "H": None, "h_source": "unavailable",
               "inliers": 0, "reprojection_err_px": None}]
    out = project_tracklets_with_v46_h(tracklets=tracklets, h_rows=h_rows)
    assert out[0]["court_x"] is None and out[0]["court_y"] is None
    assert out[0]["court_region"] == "unknown"
    assert out[0]["h_source"] == "unavailable"


@pytest.mark.parametrize(
    ("h_rows", "message"),
    [
        ([], "no v46 H row"),
        ([{"frame_idx": 1, "H": _translation_h(), "h_source": "anchored"},
          {"frame_idx": 1, "H": _translation_h(), "h_source": "flowed"}],
         "duplicate v46 H frame"),
        ([{"frame_idx": 1, "H": None, "h_source": "anchored"}],
         "requires a valid H"),
        ([{"frame_idx": 1, "H": _translation_h(), "h_source": "unavailable"}],
         "must have H=null"),
    ],
)
def test_v46_projection_fails_closed(h_rows: list[dict], message: str) -> None:
    with pytest.raises(CourtJoinError, match=message):
        project_tracklets_with_v46_h(tracklets=[_tracklet(frame=1)], h_rows=h_rows)


def test_v46_projection_rejects_duplicate_tracklet_key() -> None:
    h_rows = [{"frame_idx": 1, "H": _translation_h(), "h_source": "anchored"}]
    with pytest.raises(CourtJoinError, match="duplicate tracklet join key"):
        project_tracklets_with_v46_h(
            tracklets=[_tracklet(frame=1), _tracklet(frame=1)], h_rows=h_rows
        )


def test_build_v46_package_binds_inputs_and_is_deterministic(tmp_path: Path) -> None:
    tk = tmp_path / "tk.jsonl"
    tk.write_text(
        json.dumps(_tracklet(frame=0, x1=100, x2=120, y2=200)) + "\n"
        + json.dumps(_tracklet(frame=1)) + "\n",
        encoding="utf-8",
    )
    vh = tmp_path / "v46-h.jsonl"
    vh.write_text(
        json.dumps({"frame_idx": 0, "H": _translation_h(), "h_source": "anchored",
                    "inliers": 12, "reprojection_err_px": 1.0}) + "\n"
        + json.dumps({"frame_idx": 1, "H": None, "h_source": "unavailable",
                      "inliers": 0, "reprojection_err_px": None}) + "\n",
        encoding="utf-8",
    )
    vm = tmp_path / "manifest.json"
    vm.write_text(json.dumps({"advisory_only": True, "gold_eligible": False,
                              "test10_opened": False}) + "\n", encoding="utf-8")

    first = tmp_path / "first"
    second = tmp_path / "second"
    m1 = build_v46_court_enriched_package(
        tracklets_path=tk, v46_h_path=vh, v46_manifest_path=vm,
        output_dir=first, game="test9",
    )
    m2 = build_v46_court_enriched_package(
        tracklets_path=tk, v46_h_path=vh, v46_manifest_path=vm,
        output_dir=second, game="test9",
    )
    assert m1["court_region_counts"] == {"inside": 1, "outside": 0, "unknown": 1}
    assert m1["h_source_counts"] == {"anchored": 1, "unavailable": 1}
    assert m1["inputs"]["v46_h"]["sha256"]
    assert m1["inputs"]["v46_manifest"]["sha256"]
    assert (first / "tracklets_court.jsonl").read_bytes() == (
        second / "tracklets_court.jsonl"
    ).read_bytes()
    assert m1["outputs"] == m2["outputs"]


def test_build_v46_package_rejects_unsafe_manifest(tmp_path: Path) -> None:
    tk = tmp_path / "tk.jsonl"
    tk.write_text(json.dumps(_tracklet(frame=0)) + "\n", encoding="utf-8")
    vh = tmp_path / "v46-h.jsonl"
    vh.write_text(json.dumps({"frame_idx": 0, "H": None,
                              "h_source": "unavailable"}) + "\n", encoding="utf-8")
    vm = tmp_path / "manifest.json"
    vm.write_text(json.dumps({"advisory_only": False, "gold_eligible": False,
                              "test10_opened": False}) + "\n", encoding="utf-8")
    with pytest.raises(CourtJoinError, match="advisory_only"):
        build_v46_court_enriched_package(
            tracklets_path=tk, v46_h_path=vh, v46_manifest_path=vm,
            output_dir=tmp_path / "out", game="test9",
        )


def test_build_v46_package_rejects_all_unavailable(tmp_path: Path) -> None:
    tk = tmp_path / "tk.jsonl"
    tk.write_text(json.dumps(_tracklet(frame=0)) + "\n", encoding="utf-8")
    vh = tmp_path / "v46-h.jsonl"
    vh.write_text(json.dumps({"frame_idx": 0, "H": None,
                              "h_source": "unavailable"}) + "\n", encoding="utf-8")
    vm = tmp_path / "manifest.json"
    vm.write_text(json.dumps({"advisory_only": True, "gold_eligible": False,
                              "test10_opened": False}) + "\n", encoding="utf-8")
    with pytest.raises(CourtJoinError, match="unavailable for every tracklet row"):
        build_v46_court_enriched_package(
            tracklets_path=tk, v46_h_path=vh, v46_manifest_path=vm,
            output_dir=tmp_path / "out", game="test9",
        )
    assert not (tmp_path / "out").exists()
