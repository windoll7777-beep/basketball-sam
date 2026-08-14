from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from build_window_joint_ownership_inputs import BootstrapOwner, build_window_joint_ownership_inputs
from materialize_window_joint_ownership_video import (
    assignment_boxes_from_instances,
    read_video_frames,
    render_annotated_window_video,
)
from window_joint_anonymous_ownership_solver import solve_window_joint_anonymous_ownership


def _row(frame: int, tracklet: int, x: float) -> dict:
    return {
        "frame_idx": frame,
        "tracklet_id": tracklet,
        "cls": "player",
        "score": 0.9,
        "x1": x,
        "y1": 8,
        "x2": x + 16,
        "y2": 40,
    }


def _write_video(path: Path, count: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    assert writer.isOpened()
    for index in range(count):
        writer.write(np.full((48, 64, 3), index * 20, dtype=np.uint8))
    writer.release()


def test_renderer_refuses_truncated_source_and_writes_every_requested_frame(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, 5)
    frames = read_video_frames(video, 1, 3)
    assert sorted(frames) == [1, 2, 3]
    try:
        read_video_frames(video, 1, 8)
    except ValueError as error:
        assert "incomplete materialization window" in str(error)
    else:
        raise AssertionError("short source video must fail closed")

    owners = (BootstrapOwner("P01", 1, 2, "registered_unique_tracker_owner"),)
    rows = tuple(_row(frame, 2, 10) for frame in range(1, 4))
    inputs = build_window_joint_ownership_inputs(rows, owners, frame_start=1, frame_end=3)
    report = solve_window_joint_anonymous_ownership(inputs)
    overlay = assignment_boxes_from_instances(
        report,
        {frame.frame_idx: {instance.instance_id: instance.bbox for instance in frame.instances} for frame in inputs},
    )
    output = tmp_path / "out.mp4"
    written = render_annotated_window_video(
        report,
        frames,
        overlay,
        frame_start=1,
        frame_end=3,
        output=output,
        rejected_identity_ids=("P08",),
    )
    assert written == 3
    cap = cv2.VideoCapture(str(output))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    cap.release()
