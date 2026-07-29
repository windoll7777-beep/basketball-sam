from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from validate_fps_aware_detector_bundle import validate_bundle


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def fixture(root: Path) -> tuple[Path, Path, Path, Path]:
    frames_dir = root / "materialized" / "frames"
    frames_dir.mkdir(parents=True)
    frame_0 = frames_dir / "f000000.jpg"
    frame_1 = frames_dir / "f000001.jpg"
    frame_0.write_bytes(b"frame-0")
    frame_1.write_bytes(b"frame-1")
    video_sha = "v" * 64
    samples_sha = "s" * 64
    tracklets_sha = "t" * 64
    selection = root / "selection.json"
    write_json(
        selection,
        {
            "competition": "CBA",
            "detector_outputs_opened": False,
            "evaluation_scope": "parameter_frozen_cross_domain_audit",
            "exposure_tier": "unreviewed_predictions_only",
            "final_test_eligible": False,
            "identity_labels_opened": False,
            "labels_used": False,
            "production_change_allowed": False,
            "training_allowed": False,
            "inputs": {
                "video": {"sha256": video_sha},
                "tracklets": {"sha256": tracklets_sha},
            },
            "output": {"frame_samples": {"sha256": samples_sha}},
            "selection": {"selected": {"start": 0, "end": 1, "frame_count": 2}},
            "time_contract": {
                "target_parameters": {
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
            },
        },
    )
    materialization = root / "materialized" / "manifest.json"
    write_json(
        materialization,
        {
            "inputs": {
                "video": {"sha256": video_sha},
                "samples": {"sha256": samples_sha},
            },
            "summary": {"first_frame": 0, "last_frame": 1, "unique_frames": 2},
            "output": {
                "frames": [
                    {
                        "frame_idx": 0,
                        "path": "frames/f000000.jpg",
                        "sha256": sha256_file(frame_0),
                    },
                    {
                        "frame_idx": 1,
                        "path": "frames/f000001.jpg",
                        "sha256": sha256_file(frame_1),
                    },
                ]
            },
        },
    )
    common_inputs = {
        "tracklets": {"sha256": tracklets_sha},
        "frames_dir": str(frames_dir),
        "frame_start": 0,
        "frame_end": 1,
    }
    gap = root / "gap.json"
    write_json(
        gap,
        {
            "advisory_only": True,
            "inputs": common_inputs,
            "parameters": {
                "context_frames": 5,
                "gap_saturation_frames": 20,
                "min_missing_frames": 2,
                "appearance_threshold": 0.38,
                "score_threshold": 0.55,
            },
            "summary": {"appearance_unavailable": 0},
            "events": [
                {
                    "left_frame": 0,
                    "right_frame": 1,
                    "boundary_candidate": True,
                }
            ],
        },
    )
    continuous = root / "continuous.json"
    write_json(
        continuous,
        {
            "advisory_only": True,
            "inputs": common_inputs,
            "parameters": {
                "context_frames": 7,
                "guard_frames": 4,
                "min_context_frames": 5,
                "separation_frames": 16,
                "appearance_threshold": 0.38,
                "score_threshold": 0.55,
            },
            "summary": {
                "appearance_unavailable_splits": 0,
                "missing_frame_images": 0,
            },
            "candidates": [{"left_stable_frame": 0, "right_stable_frame": 1}],
        },
    )
    return selection, materialization, gap, continuous


def test_valid_bundle_is_bound_and_label_blind() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory))
        report = validate_bundle(
            selection_path=paths[0],
            materialization_path=paths[1],
            gap_path=paths[2],
            continuous_path=paths[3],
        )
        assert report["validation"] == {
            "all_checks_passed": True,
            "frame_range": [0, 1],
            "materialized_frames_verified": 2,
            "gap_candidates": 1,
            "continuous_candidates": 1,
        }
        assert report["labels_used"] is False
        assert report["training_allowed"] is False


def test_parameter_drift_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory))
        gap = json.loads(paths[2].read_text(encoding="utf-8"))
        gap["parameters"]["context_frames"] = 3
        write_json(paths[2], gap)
        try:
            validate_bundle(
                selection_path=paths[0],
                materialization_path=paths[1],
                gap_path=paths[2],
                continuous_path=paths[3],
            )
        except ValueError as error:
            assert "FPS time contract" in str(error)
        else:
            raise AssertionError("parameter drift was accepted")


def test_frame_mutation_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory))
        frame = paths[1].parent / "frames" / "f000001.jpg"
        frame.write_bytes(b"mutated")
        try:
            validate_bundle(
                selection_path=paths[0],
                materialization_path=paths[1],
                gap_path=paths[2],
                continuous_path=paths[3],
            )
        except ValueError as error:
            assert "checksum mismatch" in str(error)
        else:
            raise AssertionError("mutated materialized frame was accepted")


def test_non_cba_selection_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as directory:
        paths = fixture(Path(directory))
        selection = json.loads(paths[0].read_text(encoding="utf-8"))
        selection["competition"] = "FIBA"
        write_json(paths[0], selection)
        try:
            validate_bundle(
                selection_path=paths[0],
                materialization_path=paths[1],
                gap_path=paths[2],
                continuous_path=paths[3],
            )
        except ValueError as error:
            assert "competition must be CBA" in str(error)
        else:
            raise AssertionError("non-CBA bundle was accepted")


if __name__ == "__main__":
    test_valid_bundle_is_bound_and_label_blind()
    test_parameter_drift_fails_closed()
    test_frame_mutation_fails_closed()
    test_non_cba_selection_fails_closed()
    print("OK: 4 FPS-aware detector bundle tests passed")
