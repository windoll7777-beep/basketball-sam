"""Focused contract tests for the R9 multi-game blind-review builder."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_reid_blind_review as builder
import normalize_reid_review_tracklets as normalizer


def rows(game: str, count: int = 8, shot: int = 1) -> list[dict]:
    return [{"game_id": game, "shot_id": shot, "tracklet_id": i, "source_frame_idx": i, "video_frame_idx": i, "x1": 3, "y1": 3, "x2": 20, "y2": 27, "team_id": "home", "team_confidence": 1.0, "court_inside": True} for i in range(count)]


def edge(left: int, right: int, allowed: bool, decision: str, pair: str, hard: str | None = None, gap: int = 1) -> dict:
    return {"pair_key": pair, "left_tracklet_key": f"1:{left}", "right_tracklet_key": f"1:{right}", "allowed": allowed, "hard_rejection": hard, "gap_frames": gap, "evidence_mode": "pixel_extrap" if allowed else None, "evidence_cost": 0.1 if allowed else None, "temporal_gap_cost": 0.01 if allowed else None, "decision": decision}


def indexed(game: str = "g") -> dict:
    return builder.index_tracklets(rows(game), game, {"1": (0, 20, 0, 20)})


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values))


def write_video(path: Path, frames: int = 8) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (32, 32))
    if not writer.isOpened():
        raise RuntimeError("video writer unavailable")
    for i in range(frames):
        writer.write(np.full((32, 32, 3), i * 20, dtype=np.uint8))
    writer.release()


def t_allowed_not_final_decision_defines_review_kind() -> None:
    tracks = indexed()
    pairs = builder.paired_edges([edge(0, 1, True, "different", "p")], [edge(0, 1, True, "rejected", "p")], tracks, "g")
    pool = builder.build_game_pool("g", 25.0, pairs, tracks, {}, 1.0)
    assert pool[0]["review_kind"] == "continuation"
    pairs = builder.paired_edges([edge(2, 3, False, "accepted", "q", "cross_team")], [edge(2, 3, False, "uncertain", "q", "cross_team")], tracks, "g")
    assert builder.build_game_pool("g", 25.0, pairs, tracks, {}, 1.0)[0]["review_kind"] == "rejection"


def t_frozen_invariant_drift_fails() -> None:
    a, b = edge(0, 1, True, "accepted", "p"), edge(0, 1, True, "accepted", "p")
    b["temporal_gap_cost"] = 0.02
    try:
        builder.paired_edges([a], [b], indexed(), "g")
    except ValueError as error:
        assert "invariant drift" in str(error)
    else:
        raise AssertionError("A/B invariant drift accepted")


def t_pair_set_and_direction_mismatch_fail() -> None:
    tracks = indexed()
    a = edge(0, 1, True, "accepted", "p")
    for b, expected in ((edge(0, 1, True, "accepted", "q"), "pair-key mismatch"), (edge(1, 0, True, "accepted", "p"), "endpoint direction")):
        try:
            builder.paired_edges([a], [b], tracks, "g")
        except ValueError as error:
            assert expected in str(error)
        else:
            raise AssertionError(f"{expected} accepted")


def t_candidate_flags_come_from_immutable_metadata() -> None:
    values = rows("g", 2)
    left_rows = [dict(values[0], source_frame_idx=frame, video_frame_idx=frame) for frame in (0, 2, 3, 4, 5)]
    right_rows = [dict(values[1], source_frame_idx=frame, video_frame_idx=frame) for frame in range(40, 45)]
    tracks = builder.index_tracklets(left_rows + right_rows, "g", {"1": (0, 50, 0, 50)})
    candidate = edge(0, 1, False, "rejected", "p", "time_order", 38)
    pairs = builder.paired_edges([candidate], [dict(candidate)], tracks, "g")
    pool = builder.build_game_pool("g", 25.0, pairs, tracks, {"1:1": {"multi_person"}}, 1.0)
    assert set(pool[0]["candidate_flags"]) >= {"hard_same_team", "overlap_time_order", "occlusion", "multi_person", "long_gap"}


def t_hard_rejection_gap_comes_from_bound_tracklets() -> None:
    values = rows("g", 2)
    left = [dict(values[0], source_frame_idx=frame, video_frame_idx=frame) for frame in range(5)]
    right = [dict(values[1], source_frame_idx=frame, video_frame_idx=frame) for frame in range(40, 45)]
    flags = builder.candidate_flags({"allowed": False, "hard_rejection": "cross_team"}, left, right, {}, 25.0, 1.0)
    assert "long_gap" in flags and "short_gap" not in flags, flags


def t_current_r9_tracklets_normalize_with_provenance() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source, output, provenance = root / "raw.jsonl", root / "normalized.jsonl", root / "provenance.json"
        write_jsonl(source, [{"shot_id": 0, "tracklet_id": 7, "frame_idx": 11, "x1": 1, "y1": 2, "x2": 3, "y2": 4}])
        record = normalizer.normalize(source, output, provenance, "testing-fiba", "frame_idx", "frame_idx")
        normalized = json.loads(output.read_text())
        assert (normalized["game_id"], normalized["source_frame_idx"], normalized["video_frame_idx"]) == ("testing-fiba", 11, 11)
        assert record["input"]["sha256"] == normalizer.sha256(source)
        assert record["output"]["sha256"] == normalizer.sha256(output)


def t_current_r9_quality_team_and_court_schema_is_supported() -> None:
    quality = builder.quality_flags(
        [
            {"positive_group_key": "shot0:tracklet7", "quality_label": "multi_person"},
            {"shot_id": 0, "source_tracklet_id": 7, "quality_label": "heavy_occlusion"},
        ],
        "cba-test1",
    )
    assert quality["0:7"] == {"multi_person", "occlusion"}

    def current_row(tracklet_id: int, frame: int, region: str) -> dict:
        return {
            "game_id": "cba-test1",
            "shot_id": 0,
            "tracklet_id": tracklet_id,
            "source_frame_idx": frame,
            "video_frame_idx": frame,
            "x1": 3,
            "y1": 3,
            "x2": 20,
            "y2": 27,
            "team_id": None,
            "team": "A",
            "court_region": region,
        }

    left = [current_row(7, frame, "inside") for frame in range(5)]
    right = [current_row(8, frame, "outside") for frame in range(6, 11)]
    candidate = {
        "left_tracklet_key": "0:7",
        "right_tracklet_key": "0:8",
        "allowed": False,
        "hard_rejection": "cross_team",
        "gap_frames": 1,
    }
    flags = builder.candidate_flags(candidate, left, right, quality, 25.0, 1.0)
    assert {"hard_same_team", "multi_person", "occlusion", "court_boundary"} <= set(flags)


def t_cross_shot_pair_requires_hard_reset_and_is_not_sampled() -> None:
    values = rows("g", 2, 1) + rows("g", 2, 2)
    values[2]["tracklet_id"] = 2
    values[3]["tracklet_id"] = 3
    tracks = builder.index_tracklets(values, "g", {"1": (0, 20, 0, 20), "2": (0, 20, 0, 20)})
    candidate = edge(0, 2, False, "rejected", "p", "cross_shot_reset")
    candidate["right_tracklet_key"] = "2:2"
    assert builder.paired_edges([candidate], [dict(candidate)], tracks, "g") == []
    for broken in (
        {key: value for key, value in candidate.items() if key != "allowed"},
        {key: value for key, value in candidate.items() if key != "decision"},
    ):
        try:
            builder.paired_edges([broken], [dict(broken)], tracks, "g")
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete cross-shot reset accepted")
    try:
        builder.paired_edges([candidate], [], tracks, "g")
    except ValueError as error:
        assert "pair-key mismatch" in str(error)
    else:
        raise AssertionError("one-sided cross-shot reset accepted")
    unsafe = dict(candidate, allowed=True, hard_rejection=None, decision="accepted")
    try:
        builder.paired_edges([unsafe], [dict(unsafe)], tracks, "g")
    except ValueError as error:
        assert "unsafe cross-shot" in str(error)
    else:
        raise AssertionError("unsafe cross-shot edge accepted")


def t_required_strata_failure_is_closed() -> None:
    selected = [{"candidate_flags": ["short_gap"], "game_id": "g", "source_fps": 25.0, "review_kind": "continuation"}]
    try:
        builder.validate_required_coverage(selected, {"occlusion": 1})
    except ValueError as error:
        assert "required stratum" in str(error)
    else:
        raise AssertionError("missing required stratum accepted")


def create_game(root: Path, game: str, fps: float) -> dict:
    video, raw_path, tracks_path, provenance_path, a_path, b_path = root / f"{game}.avi", root / f"{game}-raw.jsonl", root / f"{game}-tracks.jsonl", root / f"{game}-normalization.json", root / f"{game}-a.jsonl", root / f"{game}-b.jsonl"
    write_video(video)
    values = rows(game)
    values[0]["court_inside"] = False
    values[1]["court_inside"] = True
    raw_values = []
    for value in values:
        raw = {key: item for key, item in value.items() if key not in {"game_id", "source_frame_idx", "video_frame_idx"}}
        raw["frame_idx"] = value["source_frame_idx"]
        raw_values.append(raw)
    write_jsonl(raw_path, raw_values)
    normalizer.normalize(raw_path, tracks_path, provenance_path, game, "frame_idx", "frame_idx")
    a_rows = [edge(0, 1, True, "different", "p1", gap=2), edge(2, 3, False, "accepted", "p2", "time_order", 0)]
    b_rows = [edge(0, 1, True, "rejected", "p1", gap=2), edge(2, 3, False, "uncertain", "p2", "time_order", 0)]
    write_jsonl(a_path, a_rows); write_jsonl(b_path, b_rows)
    bound = lambda path: {"path": path.name, "sha256": builder.sha256(path)}
    return {"game_id": game, "source_fps": fps, "video": bound(video), "tracklets": bound(tracks_path), "normalization_provenance": bound(provenance_path), "edge_evidence_a": bound(a_path), "edge_evidence_b": bound(b_path), "reviewed_shot_ranges": [{"shot_id": 1, "start_source_frame_idx": 0, "end_source_frame_idx": 7, "start_video_frame_idx": 0, "end_video_frame_idx": 7}]}


def make_manifest(root: Path) -> Path:
    manifest = {"schema_version": 2, "frame_coordinate_contract": {"source": "source_frame_idx", "video": "video_frame_idx", "scope": "same_game_same_shot"}, "long_gap_seconds": 1.0, "required_strata_minimums": {"game:cba-test1": 1, "game:testing": 1, "fps:25": 1, "fps:50": 1, "overlap_time_order": 1, "court_boundary": 1}, "games": [create_game(root, "cba-test1", 25.0), create_game(root, "testing", 50.0)]}
    path = root / "binding.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def t_wrong_video_and_tracklet_checksums_fail() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); manifest_path = make_manifest(root)
        manifest = json.loads(manifest_path.read_text())
        for field in ("video", "tracklets"):
            broken = json.loads(json.dumps(manifest)); broken["games"][0][field]["sha256"] = "0" * 64
            path = root / f"broken-{field}.json"; path.write_text(json.dumps(broken))
            try:
                builder.load_binding(path)
            except ValueError as error:
                assert "checksum mismatch" in str(error)
            else:
                raise AssertionError(f"wrong {field} checksum accepted")


def t_normalization_provenance_chain_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); manifest_path = make_manifest(root)
        manifest = json.loads(manifest_path.read_text())
        provenance_spec = manifest["games"][0]["normalization_provenance"]
        provenance_path = root / provenance_spec["path"]
        provenance = json.loads(provenance_path.read_text())
        provenance["row_count"] += 1
        provenance_path.write_text(json.dumps(provenance, sort_keys=True))
        provenance_spec["sha256"] = builder.sha256(provenance_path)
        manifest_path.write_text(json.dumps(manifest, sort_keys=True))
        try:
            builder.load_binding(manifest_path)
        except ValueError as error:
            assert "row-count mismatch" in str(error)
        else:
            raise AssertionError("tampered normalization provenance accepted")


def t_combined_multigame_build_is_deterministic_and_blind() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); binding = make_manifest(root)
        manifest, contexts, pool = builder.load_binding(binding)
        assert {row["game_id"] for row in pool} == {"cba-test1", "testing"}
        assert {row["source_fps"] for row in pool} == {25.0, 50.0}
        selected = builder.select(pool, "continuation", 2, 7) + builder.select(pool, "rejection", 2, 7)
        coverage = builder.validate_required_coverage(selected, manifest["required_strata_minimums"])
        assert coverage["game:cba-test1"] == 2 and coverage["game:testing"] == 2
        output = root / "out"; output.mkdir()
        blind, private = builder.render(selected, contexts, output, 1, builder.sha256(binding))
        builder.write_html(blind, output, builder.sha256(binding))
        page = (output / "review.html").read_text()
        assert "r9labels:" + builder.sha256(binding)[:16] in page
        assert "filter(([id])=>ids.has(id))" in page
        builder.assert_blind(blind, page)
        serialized = json.dumps(blind) + page
        for secret in ("cba-test1", "testing", "source_frame_idx", "video_frame_idx", "p1", "p2", "25.0", "50.0"):
            assert secret not in serialized
        assert all("_f" not in item["path"] for row in blind for item in row["evidence"])
        assert all("source_frame_idx" in item and "video_frame_idx" in item for row in private for item in row["evidence"])
        again = builder.select(pool, "continuation", 2, 7) + builder.select(pool, "rejection", 2, 7)
        assert [(r["game_id"], r["pair_key"]) for r in selected] == [(r["game_id"], r["pair_key"]) for r in again]

        final_output = root / "final"
        original_argv = sys.argv
        sys.argv = ["build_reid_blind_review.py", "--binding-manifest", str(binding), "--output", str(final_output), "--seed", "7", "--continuation-count", "2", "--rejection-count", "2", "--review-frames-per-side", "1"]
        try:
            assert builder.main() == 0
        finally:
            sys.argv = original_argv
        result = json.loads((final_output / "manifest.json").read_text())
        assert result["game_distribution"] == {"cba-test1": 2, "testing": 2}
        assert result["fps_distribution"] == {"25": 2, "50": 2}
        assert result["selected_kind_distribution"] == {"continuation": 2, "rejection": 2}


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test(); print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
