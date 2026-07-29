from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fps_time_contract import build_time_contract, scale_sample_count
from freeze_fps_aware_track_atom_audit import frame_samples, freeze_audit


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def track_row(frame_idx: int, tracklet_id: int, team: str, x1: int) -> dict:
    return {
        "frame_idx": frame_idx,
        "shot_id": 0 if frame_idx < 15 else (1 if frame_idx < 20 else 2),
        "team": team,
        "tracklet_id": tracklet_id,
        "x1": x1,
        "x2": x1 + 20,
        "y1": 0,
        "y2": 40,
    }


def fixture(root: Path) -> tuple[Path, Path, Path]:
    video = root / "video.mp4"
    video.write_bytes(b"frozen-video")
    shots = root / "shots.jsonl"
    write_jsonl(
        shots,
        [
            {"end_frame": 14, "kind": "live", "shot_id": 0, "start_frame": 0},
            {"end_frame": 19, "kind": "nonlive", "shot_id": 1, "start_frame": 15},
            {"end_frame": 29, "kind": "live", "shot_id": 2, "start_frame": 20},
        ],
    )
    tracklets = root / "tracklets.jsonl"
    rows = []
    for frame in range(30):
        rows.append(track_row(frame, 1, "A", 0))
        rows.append(track_row(frame, 2, "A", 5 if frame < 10 else 40))
    write_jsonl(tracklets, rows)
    return video, shots, tracklets


def test_50fps_contract_preserves_reference_time() -> None:
    contract = build_time_contract(50.0)
    assert contract["target_parameters"] == {
        "selection": {"window_frames": 241},
        "gap_detector": {
            "context_frames": 5,
            "gap_saturation_frames": 20,
            "min_missing_frames": 2,
        },
        "continuous_detector": {
            "context_frames": 7,
            "guard_frames": 4,
            "min_context_frames": 5,
            "separation_frames": 16,
        },
    }
    assert scale_sample_count(121, 50.0, 25.0) == 241


def test_freeze_binds_inputs_excludes_nonlive_and_marks_exposure() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        video, shots, tracklets = fixture(root)
        report = freeze_audit(
            competition="CBA",
            game_id="game",
            video_path=video,
            tracklets_path=tracklets,
            shots_path=shots,
            video_frames=30,
            fps=1.0,
            reference_fps=10.0,
            exposure_tier="unreviewed_predictions_only",
            top_k=5,
        )
        assert report["labels_used"] is False
        assert report["identity_labels_opened"] is False
        assert report["detector_outputs_opened"] is False
        assert report["final_test_eligible"] is False
        assert report["evaluation_scope"] == "parameter_frozen_cross_domain_audit"
        assert report["selection"]["parameters"]["excluded_ranges"] == [[15, 19]]
        assert report["selection"]["selected"]["end"] <= 14


def test_noncontiguous_shots_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        video, shots, tracklets = fixture(root)
        rows = [json.loads(line) for line in shots.read_text().splitlines()]
        rows[1]["start_frame"] = 11
        write_jsonl(shots, rows)
        try:
            freeze_audit(
                competition="CBA",
                game_id="game",
                video_path=video,
                tracklets_path=tracklets,
                shots_path=shots,
                video_frames=30,
                fps=10.0,
                reference_fps=10.0,
                exposure_tier="unseen",
                top_k=5,
            )
        except ValueError as error:
            assert "contiguously cover" in str(error)
        else:
            raise AssertionError("non-contiguous shots were accepted")


def test_frame_samples_cover_only_the_frozen_window() -> None:
    rows = frame_samples("game", {"start": 4, "end": 6})
    assert [row["frame_idx"] for row in rows] == [4, 5, 6]
    assert all(set(row) == {"frame_idx", "frame_path", "sample_id"} for row in rows)


def test_non_cba_competition_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        video, shots, tracklets = fixture(root)
        try:
            freeze_audit(
                competition="FIBA",
                game_id="game",
                video_path=video,
                tracklets_path=tracklets,
                shots_path=shots,
                video_frames=30,
                fps=10.0,
                reference_fps=10.0,
                exposure_tier="unseen",
                top_k=5,
            )
        except ValueError as error:
            assert "competition must be CBA" in str(error)
        else:
            raise AssertionError("non-CBA input was accepted")


if __name__ == "__main__":
    test_50fps_contract_preserves_reference_time()
    test_freeze_binds_inputs_excludes_nonlive_and_marks_exposure()
    test_noncontiguous_shots_fail_closed()
    test_frame_samples_cover_only_the_frozen_window()
    test_non_cba_competition_fails_closed()
    print("OK: 5 FPS-aware track-atom audit tests passed")
