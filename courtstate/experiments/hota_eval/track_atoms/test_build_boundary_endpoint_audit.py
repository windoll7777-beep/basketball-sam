from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_boundary_endpoint_audit import build_package, build_rows


def fixtures() -> tuple[dict, dict, dict, list[dict]]:
    audit = {
        "advisory_only": True,
        "production_change_allowed": False,
        "gap": {
            "events": [
                {
                    "tracklet_key": "0:1",
                    "left_frame": 1,
                    "right_frame": 3,
                    "label": "different_identity",
                    "gold_eligible": True,
                    "predicted_boundary": False,
                    "score": 0.2,
                    "outcome": "fn",
                },
                {
                    "tracklet_key": "0:2",
                    "left_frame": 1,
                    "right_frame": 3,
                    "label": "same_identity",
                    "gold_eligible": True,
                    "predicted_boundary": False,
                    "score": 0.1,
                    "outcome": "tn",
                },
            ]
        },
        "continuous": {
            "events": [
                {
                    "tracklet_key": "0:3",
                    "split_after_frame": 1,
                    "label": "same_identity",
                    "gold_eligible": True,
                    "predicted_boundary": True,
                    "score": 0.9,
                    "outcome": "fp",
                },
                {
                    "tracklet_key": "0:4",
                    "split_after_frame": 1,
                    "label": "uncertain",
                    "gold_eligible": False,
                    "predicted_boundary": True,
                    "score": 0.8,
                    "outcome": "excluded_ineligible",
                },
            ]
        },
    }
    gap = {
        "events": [
            {
                "tracklet_key": tracklet,
                "left_frame": 1,
                "right_frame": 3,
                "features": {
                    "left_descriptor_frames": [1],
                    "right_descriptor_frames": [3],
                },
            }
            for tracklet in ("0:1", "0:2")
        ]
    }
    continuous = {
        "candidates": [
            {
                "tracklet_key": tracklet,
                "split_after_frame": 1,
                "features": {
                    "left_descriptor_frames": [1],
                    "right_descriptor_frames": [3],
                },
            }
            for tracklet in ("0:3", "0:4")
        ]
    }
    tracks = [
        {
            "frame_idx": frame,
            "tracklet_key": tracklet,
            "x1": 2,
            "y1": 3,
            "x2": 22,
            "y2": 43,
            "score": 0.9,
        }
        for tracklet in ("0:1", "0:2", "0:3", "0:4")
        for frame in (1, 3)
    ]
    return audit, gap, continuous, tracks


def make_frames(root: Path) -> None:
    root.mkdir(parents=True)
    for frame_idx, value in ((1, 32), (3, 96)):
        image = np.full((64, 48, 3), value, dtype=np.uint8)
        assert cv2.imwrite(str(root / f"f{frame_idx:06d}.jpg"), image)


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def test_rows_separate_labels_from_samples() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        frames = root / "frames"
        make_frames(frames)
        audit, gap, continuous, tracks = fixtures()
        samples, cases, frame_rows = build_rows(audit, gap, continuous, tracks, frames)
        assert len(cases) == 4
        assert sum(case["primary_error"] for case in cases) == 2
        assert len(samples) == 8
        assert len(frame_rows) == 2
        forbidden = {"label", "gold_eligible", "detector_outcome", "detector_score"}
        assert all(not (forbidden & set(sample)) for sample in samples)
        assert {case["label"] for case in cases} == {
            "same_identity",
            "different_identity",
            "uncertain",
        }


def test_missing_endpoint_observation_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        frames = Path(tmp) / "frames"
        make_frames(frames)
        audit, gap, continuous, tracks = fixtures()
        tracks = [
            row
            for row in tracks
            if not (row["tracklet_key"] == "0:1" and row["frame_idx"] == 3)
        ]
        try:
            build_rows(audit, gap, continuous, tracks, frames)
        except ValueError as error:
            assert "missing endpoint observation" in str(error)
        else:
            raise AssertionError("missing endpoint observation was accepted")


def test_package_is_deterministic_and_content_bound() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        frames = root / "frames"
        make_frames(frames)
        audit, gap, continuous, tracks = fixtures()
        paths = {
            "audit": root / "audit.json",
            "gap": root / "gap.json",
            "continuous": root / "continuous.json",
            "tracks": root / "tracks.json",
        }
        for name, payload in (
            ("audit", audit),
            ("gap", gap),
            ("continuous", continuous),
            ("tracks", tracks),
        ):
            write_json(paths[name], payload)
        first = root / "first"
        second = root / "second"
        first_manifest = build_package(
            paths["audit"],
            paths["gap"],
            paths["continuous"],
            paths["tracks"],
            frames,
            first,
            competition="CBA",
        )
        second_manifest = build_package(
            paths["audit"],
            paths["gap"],
            paths["continuous"],
            paths["tracks"],
            frames,
            second,
            competition="CBA",
        )
        assert (first / "manifest.json").read_bytes() == (
            second / "manifest.json"
        ).read_bytes()
        assert (first / "samples.jsonl").read_bytes() == (
            second / "samples.jsonl"
        ).read_bytes()
        assert (first / "private_cases.jsonl").read_bytes() == (
            second / "private_cases.jsonl"
        ).read_bytes()
        assert (first / "pose_tracks.jsonl").read_bytes() == (
            second / "pose_tracks.jsonl"
        ).read_bytes()
        assert first_manifest == second_manifest
        assert first_manifest["competition"] == "CBA"
        assert first_manifest["summary"] == {
            "cases": 4,
            "primary_error_cases": 2,
            "confirmed_control_cases": 1,
            "uncertain_cases": 1,
            "unique_samples": 8,
            "unique_frames": 2,
            "detector_outcomes": {
                "excluded_ineligible": 1,
                "fn": 1,
                "fp": 1,
                "tn": 1,
            },
            "final_labels": {
                "different_identity": 1,
                "same_identity": 2,
                "uncertain": 1,
            },
        }


def test_non_cba_competition_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        frames = root / "frames"
        make_frames(frames)
        audit, gap, continuous, tracks = fixtures()
        paths = {
            "audit": root / "audit.json",
            "gap": root / "gap.json",
            "continuous": root / "continuous.json",
            "tracks": root / "tracks.json",
        }
        for name, payload in (
            ("audit", audit),
            ("gap", gap),
            ("continuous", continuous),
            ("tracks", tracks),
        ):
            write_json(paths[name], payload)
        try:
            build_package(
                paths["audit"],
                paths["gap"],
                paths["continuous"],
                paths["tracks"],
                frames,
                root / "out",
                competition="FIBA",
            )
        except ValueError as error:
            assert "competition must be CBA" in str(error)
        else:
            raise AssertionError("non-CBA competition was accepted")


if __name__ == "__main__":
    test_rows_separate_labels_from_samples()
    test_missing_endpoint_observation_fails_closed()
    test_package_is_deterministic_and_content_bound()
    test_non_cba_competition_fails_closed()
    print("OK: 4 boundary endpoint-audit package tests passed")
