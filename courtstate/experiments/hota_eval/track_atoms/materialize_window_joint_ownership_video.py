"""Render a complete-window ownership review video without dropping identities."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from build_window_joint_ownership_inputs import reject_sealed_path
from window_joint_anonymous_ownership_solver import WindowOwnershipReport, require_complete_window_decisions


IDENTITY_COLORS = {
    "P01": (80, 180, 255),
    "P02": (80, 255, 160),
    "P03": (255, 160, 80),
    "P04": (180, 80, 255),
    "P05": (80, 80, 255),
    "P06": (255, 255, 80),
    "P07": (80, 255, 255),
    "P08": (120, 120, 120),
    "P09": (255, 80, 180),
    "P10": (160, 255, 80),
}


def _color(identity_id: str) -> tuple[int, int, int]:
    return IDENTITY_COLORS.get(identity_id, (0, 255, 0))


def read_video_frames(video: Path, frame_start: int, frame_end: int) -> dict[int, np.ndarray]:
    reject_sealed_path(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start):
            raise RuntimeError("cannot seek source video")
        frames: dict[int, np.ndarray] = {}
        for frame_idx in range(frame_start, frame_end + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError("incomplete materialization window")
            frames[frame_idx] = image
        return frames
    finally:
        cap.release()


def assignment_boxes_from_instances(
    report: WindowOwnershipReport,
    instances_by_frame: dict[int, dict[str, tuple[float, float, float, float]]],
) -> dict[int, list[tuple[str, tuple[int, int, int, int], str]]]:
    drawn: dict[int, list[tuple[str, tuple[int, int, int, int], str]]] = defaultdict(list)
    for result in report.frames:
        lookup = instances_by_frame.get(result.frame_idx, {})
        for row in result.assignments:
            if row.instance_id is None or row.instance_id not in lookup:
                continue
            x1, y1, x2, y2 = lookup[row.instance_id]
            drawn[result.frame_idx].append(
                (row.identity_id, (int(x1), int(y1), int(x2), int(y2)), row.status)
            )
    return dict(drawn)


def render_annotated_window_video(
    report: WindowOwnershipReport,
    frames: dict[int, np.ndarray],
    overlay: dict[int, list[tuple[str, tuple[int, int, int, int], str]]],
    *,
    frame_start: int,
    frame_end: int,
    output: Path,
    rejected_identity_ids: tuple[str, ...] = (),
    unlabeled_boxes: dict[int, list[tuple[int, int, int, int]]] | None = None,
    fps: float = 12.0,
) -> int:
    reject_sealed_path(output)
    require_complete_window_decisions(
        report,
        frame_start=frame_start,
        frame_end=frame_end,
        identity_ids=report.identities,
    )
    expected = list(range(frame_start, frame_end + 1))
    if sorted(frames) != expected:
        raise ValueError("incomplete materialization window")
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = next(iter(frames.values())).shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {output}")
    extras = unlabeled_boxes or {}
    written = 0
    try:
        for result in report.frames:
            image = frames[result.frame_idx].copy()
            for box in extras.get(result.frame_idx, []):
                cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (80, 80, 80), 1)
            for identity_id, box, status in overlay.get(result.frame_idx, []):
                color = _color(identity_id)
                thickness = 2 if status == "assigned" else 1
                cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, thickness)
                label = identity_id if status == "assigned" else f"{identity_id}?"
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                top = max(0, box[1] - text_h - 8)
                cv2.rectangle(image, (box[0], top), (box[0] + text_w + 6, box[1]), color, -1)
                cv2.putText(
                    image,
                    label,
                    (box[0] + 3, max(text_h + 2, box[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
            _draw_hud(image, result.frame_idx, result.assignments, rejected_identity_ids)
            writer.write(image)
            written += 1
    finally:
        writer.release()
    if written != len(expected):
        raise ValueError("incomplete materialization window")
    return written


def _draw_hud(image: np.ndarray, frame_idx: int, assignments, rejected_identity_ids: tuple[str, ...]) -> None:
    assigned = [row.identity_id for row in assignments if row.instance_id is not None]
    dormant = [row.identity_id for row in assignments if row.instance_id is None]
    text = (
        f"F{frame_idx} assigned {len(assigned)}/{len(assignments)} "
        f"dormant {','.join(dormant) or '-'} "
        f"excluded {','.join(rejected_identity_ids) or '-'}"
    )
    cv2.rectangle(image, (8, 8), (min(image.shape[1] - 8, 8 + 12 * len(text)), 36), (0, 0, 0), -1)
    cv2.putText(image, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
