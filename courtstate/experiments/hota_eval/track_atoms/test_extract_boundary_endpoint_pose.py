from __future__ import annotations

import numpy as np

from extract_boundary_endpoint_pose import output_record, validate_inputs


def fixtures() -> tuple[list[dict], list[dict]]:
    samples = [
        {
            "sample_id": "sample-a",
            "frame_idx": 1,
            "source_tracklet_id": 2,
            "bbox": [1, 2, 21, 42],
        }
    ]
    tracks = [
        {
            "sample_id": "sample-a",
            "frame_idx": 1,
            "obj_id": 2,
            "x1": 1,
            "y1": 2,
            "x2": 21,
            "y2": 42,
        }
    ]
    return samples, tracks


def test_label_free_sample_track_binding() -> None:
    samples, tracks = fixtures()
    assert validate_inputs(samples, tracks) == samples


def test_private_field_and_binding_mismatch_fail_closed() -> None:
    samples, tracks = fixtures()
    samples[0]["label"] = "same_identity"
    try:
        validate_inputs(samples, tracks)
    except ValueError as error:
        assert "private endpoint sample" in str(error)
    else:
        raise AssertionError("private label leak was accepted")
    samples, tracks = fixtures()
    tracks[0]["x2"] = 22
    try:
        validate_inputs(samples, tracks)
    except ValueError as error:
        assert "binding mismatch" in str(error)
    else:
        raise AssertionError("sample/track mismatch was accepted")


def test_output_record_preserves_sample_binding() -> None:
    samples, _ = fixtures()
    frame = np.full((64, 48, 3), 100, dtype=np.uint8)
    record = output_record(samples[0], frame, None, "missing")
    assert record["sample_id"] == "sample-a"
    assert record["pose_source"] == "missing"
    assert record["pose"]["pose_quality"] == 0.0
    assert record["pose"]["keypoints"] == [None] * 17


if __name__ == "__main__":
    test_label_free_sample_track_binding()
    test_private_field_and_binding_mismatch_fail_closed()
    test_output_record_preserves_sample_binding()
    print("OK: 3 endpoint frame-pose tests passed")
