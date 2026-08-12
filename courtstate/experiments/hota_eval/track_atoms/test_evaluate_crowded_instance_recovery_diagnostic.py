from evaluate_crowded_instance_recovery_diagnostic import _matched_instances, _nms


def test_nms_and_one_to_one_pose_matching() -> None:
    rf = [
        {"bbox": [0, 0, 10, 20], "score": 0.9},
        {"bbox": [0, 0, 10, 20], "score": 0.8},
        {"bbox": [12, 0, 22, 20], "score": 0.7},
    ]
    kept = _nms(rf, 0.7)
    assert len(kept) == 2
    pose = [
        {"box": [0, 0, 10, 20]},
        {"box": [12, 0, 22, 20]},
        {"box": [12, 0, 22, 20]},
    ]
    assert _matched_instances(kept, pose, 0.25) == 2


def test_pose_without_matching_detector_does_not_create_instance() -> None:
    assert _matched_instances(
        [{"bbox": [0, 0, 10, 20], "score": 0.9}],
        [{"box": [20, 0, 30, 20]}, {"box": [40, 0, 50, 20]}],
        0.25,
    ) == 0
