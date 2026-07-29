from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

import extract_boundary_endpoint_kpr as endpoint_kpr
from extract_boundary_endpoint_kpr import (
    crop_and_prompts,
    frozen_quality_score,
    output_record,
    pose_indexes,
    validate_samples,
)
from detect_track_atom_boundaries import sha256_file


def sample(frame_hash: str) -> dict:
    return {
        "sample_id": "track-0-7-f000010",
        "tracklet_key": "0:7",
        "source_tracklet_id": 7,
        "frame_idx": 10,
        "frame_path": "frames/f000010.jpg",
        "frame_sha256": frame_hash,
        "bbox": [10, 10, 40, 70],
        "detection_score": 0.9,
    }


def pose_row() -> dict:
    points = [None] * 17
    points[5] = [18, 25]
    points[6] = [32, 25]
    points[11] = [20, 50]
    points[12] = [30, 50]
    return {
        "frame_idx": 10,
        "obj_id": 7,
        "pose": {"keypoints": points, "pose_quality": 4 / 17},
    }


def test_private_fields_are_rejected() -> None:
    row = sample("x" * 64) | {"label": "same_identity"}
    try:
        validate_samples([row])
    except ValueError as error:
        assert "leaks private fields" in str(error)
    else:
        raise AssertionError("private label was accepted by feature extractor")


def test_crop_prompts_and_output_contract() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dataset = Path(tmp)
        frame_dir = dataset / "frames"
        frame_dir.mkdir()
        frame_path = frame_dir / "f000010.jpg"
        image = np.full((80, 60, 3), 120, dtype=np.uint8)
        cv2.rectangle(image, (15, 20), (35, 60), (255, 255, 255), -1)
        assert cv2.imwrite(str(frame_path), image)
        row = sample(sha256_file(frame_path))
        poses = [pose_row()]
        by_key, by_frame = pose_indexes(poses)
        request, metadata = crop_and_prompts(dataset, row, by_key, by_frame)
        assert request["image"].shape == (60, 30, 3)
        assert request["keypoints_xyc"][:, 2].sum() == 4
        assert metadata["target_prompt_available"] is True
        record = output_record(
            metadata,
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.asarray([1.0, 0.5], dtype=np.float32),
        )
        assert record["sample_id"] == row["sample_id"]
        assert record["quality_score"] > 0
        assert "label" not in record


def test_anonymous_sample_does_not_require_tracklet_key() -> None:
    row = sample("x" * 64)
    del row["tracklet_key"]
    validated = validate_samples([row])
    record = output_record(
        {
            "sample": validated[0],
            "pose_quality": 0.5,
            "target_prompt_available": True,
            "negative_prompts": 0,
            "sharpness": 100.0,
        },
        np.asarray([1.0, 0.0], dtype=np.float32),
        np.asarray([1.0], dtype=np.float32),
    )
    assert record["source_tracklet_id"] == 7
    assert "tracklet_key" not in record


def test_quality_score_rewards_better_evidence() -> None:
    weak = frozen_quality_score(0.8, 0.2, 0.2, 10.0)
    strong = frozen_quality_score(0.9, 0.9, 0.9, 300.0)
    assert 0 < weak < strong <= 1


def test_nvidia_smi_gate_fails_closed() -> None:
    original = endpoint_kpr.subprocess.run

    class Result:
        returncode = 1
        stdout = ""
        stderr = "driver mismatch"

    endpoint_kpr.subprocess.run = lambda *args, **kwargs: Result()
    try:
        endpoint_kpr.nvidia_smi_gate()
    except RuntimeError as error:
        assert "driver mismatch" in str(error)
    else:
        raise AssertionError("failed nvidia-smi Gate was accepted")
    finally:
        endpoint_kpr.subprocess.run = original


if __name__ == "__main__":
    test_private_fields_are_rejected()
    test_crop_prompts_and_output_contract()
    test_anonymous_sample_does_not_require_tracklet_key()
    test_quality_score_rewards_better_evidence()
    test_nvidia_smi_gate_fails_closed()
    print("OK: 5 boundary endpoint KPR tests passed")
