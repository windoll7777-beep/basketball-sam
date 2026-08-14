"""Build window-level ownership inputs from complete tracker rows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from detect_track_atom_boundaries import jersey_histogram
from gate_human_player_seed import HumanSeedEvidence, gate_human_player_seed
from window_joint_anonymous_ownership_solver import (
    FrameOwnershipInput,
    OwnershipIdentity,
    OwnershipInstance,
)


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class BootstrapOwner:
    identity_id: str
    sam_object_id: int
    tracklet_id: int | None
    status: str


def reject_sealed_path(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def load_jsonl(path: Path) -> tuple[dict, ...]:
    reject_sealed_path(path)
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path} line {line_number} must be an object")
        rows.append(row)
    return tuple(rows)


def identity_label(sam_object_id: int) -> str:
    return f"P{sam_object_id:02d}"


def instance_label(tracklet_id: int) -> str:
    return f"t{tracklet_id}"


def load_bootstrap_owners(path: Path) -> tuple[BootstrapOwner, ...]:
    reject_sealed_path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    decisions = payload.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        raise ValueError("bootstrap report is missing decisions")
    owners = []
    for row in decisions:
        object_id = int(row["sam_object_id"])
        tracklet = row.get("tracklet_id")
        owners.append(
            BootstrapOwner(
                identity_label(object_id),
                object_id,
                None if tracklet is None else int(tracklet),
                str(row["status"]),
            )
        )
    labels = [row.identity_id for row in owners]
    if len(labels) != len(set(labels)):
        raise ValueError("duplicate bootstrap identity")
    return tuple(sorted(owners, key=lambda row: row.sam_object_id))


def registered_owners(owners: tuple[BootstrapOwner, ...]) -> tuple[BootstrapOwner, ...]:
    return tuple(
        row
        for row in owners
        if row.tracklet_id is not None and row.status == "registered_unique_tracker_owner"
    )


def rejected_owners(owners: tuple[BootstrapOwner, ...]) -> tuple[BootstrapOwner, ...]:
    return tuple(row for row in owners if row not in registered_owners(owners))


def select_window_rows(rows: tuple[dict, ...], frame_start: int, frame_end: int) -> tuple[dict, ...]:
    if frame_start < 0 or frame_end < frame_start:
        raise ValueError("invalid frame window")
    selected = tuple(
        row
        for row in rows
        if frame_start <= int(row["frame_idx"]) <= frame_end
    )
    return tuple(sorted(selected, key=lambda row: (int(row["frame_idx"]), int(row["tracklet_id"]))))


def require_instance_frames(rows: tuple[dict, ...], frame_start: int, frame_end: int) -> None:
    present = {int(row["frame_idx"]) for row in rows}
    missing = [frame for frame in range(frame_start, frame_end + 1) if frame not in present]
    if missing:
        raise ValueError(f"incomplete materialization window: missing tracker frames {missing[:5]}")


def _bbox(row: Mapping[str, object]) -> BBox:
    return (
        float(row["x1"]),
        float(row["y1"]),
        float(row["x2"]),
        float(row["y2"]),
    )


def seed_status_for_row(row: Mapping[str, object]) -> str:
    detector = row.get("cls")
    detector_class = None if detector is None else str(detector)
    decision = gate_human_player_seed(
        HumanSeedEvidence(
            instance_label(int(row["tracklet_id"])),
            detector_class,
            None if row.get("score") is None else float(row["score"]),
            None,
            None,
            _bbox(row),
            None,
            None,
        )
    )
    return decision.status


def _appearance(frame: np.ndarray | None, bbox: BBox) -> np.ndarray | None:
    if frame is None:
        return None
    return jersey_histogram(
        frame,
        {"x1": bbox[0], "y1": bbox[1], "x2": bbox[2], "y2": bbox[3]},
    )


def build_window_joint_ownership_inputs(
    rows: tuple[dict, ...],
    owners: tuple[BootstrapOwner, ...],
    *,
    frame_start: int,
    frame_end: int,
    frames: Mapping[int, np.ndarray] | None = None,
) -> tuple[FrameOwnershipInput, ...]:
    """Use complete tracker rows; SAM archives are optional and never required."""
    window = select_window_rows(rows, frame_start, frame_end)
    require_instance_frames(window, frame_start, frame_end)
    identities = registered_owners(owners)
    if not identities:
        raise ValueError("no registered player identities")
    first_boxes: dict[int, BBox] = {}
    for row in window:
        tracklet_id = int(row["tracklet_id"])
        first_boxes.setdefault(tracklet_id, _bbox(row))
    identity_state = []
    for owner in identities:
        tracklet_id = int(owner.tracklet_id)
        previous = instance_label(tracklet_id)
        bbox = first_boxes.get(tracklet_id)
        appearance = None
        if bbox is not None and frames:
            first_frame = next(
                int(row["frame_idx"])
                for row in window
                if int(row["tracklet_id"]) == tracklet_id
            )
            appearance = _appearance(frames.get(first_frame), bbox)
        identity_state.append(
            OwnershipIdentity(
                owner.identity_id,
                previous_instance_id=previous,
                previous_bbox=bbox,
                appearance_memory=appearance,
                expected_tracker_tracklet_id=tracklet_id,
            )
        )
    built: list[FrameOwnershipInput] = []
    for frame_idx in range(frame_start, frame_end + 1):
        instances = []
        for row in window:
            if int(row["frame_idx"]) != frame_idx:
                continue
            bbox = _bbox(row)
            tracklet_id = int(row["tracklet_id"])
            instances.append(
                OwnershipInstance(
                    instance_label(tracklet_id),
                    bbox,
                    seed_status_for_row(row),
                    _appearance(None if frames is None else frames.get(frame_idx), bbox),
                    tracker_tracklet_id=tracklet_id,
                )
            )
        built.append(FrameOwnershipInput(frame_idx, tuple(identity_state), tuple(instances)))
    return tuple(built)
