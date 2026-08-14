"""Rematerialize one hold video from the identity state machine. Does not overwrite v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from detect_track_atom_boundaries import jersey_histogram
from gate_human_player_seed import HumanSeedEvidence
from hold_identity_state_machine import (
    HoldFrameInput,
    HoldIdentityState,
    HoldPersonInstance,
    bootstrap_gated_hold_assignment,
    current_atom_for_identity,
    identities_from_assignment,
    step_hold_identity_frame,
)
from hold_window_identity_assignment import identity_lookup
from materialize_window_joint_ownership_video import IDENTITY_COLORS, read_video_frames
from run_hold_window_review_video import load_linked_pairs, load_window_boxes


HANDOFFS = {"early": 0, "basket": 111, "late1": 171, "late2": 241}
ACTIVE = (("late2", 241, 299), ("late1", 171, 240), ("basket", 111, 170), ("early", 0, 110))
OWNER_CONFIRMED_LINKS = (("early-8", "late1-3"),)
REJECTED_ATOMS = frozenset({"basket-8"})
# Sequential mint is early-N=PN. Owner-facing v2 labels are not sequential.
EARLY_DISPLAY = {
    "early-1": "P01",
    "early-2": "P03",
    "early-3": "P04",
    "early-4": "P05",
    "early-5": "P06",
    "early-6": "P07",
    "early-7": "P08",
    "early-8": "P09",
    "early-9": "P10",
    "early-10": "P02",
}
MAX_PERSON_AREA = 22000
MAX_PERSON_HEIGHT = 250


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _encode_h264(source: Path, output: Path) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg failed")


def _reasonable(box: tuple[float, float, float, float] | None) -> bool:
    if box is None:
        return False
    width, height = box[2] - box[0], box[3] - box[1]
    return 20 <= width <= 160 and 80 <= height <= MAX_PERSON_HEIGHT and width * height <= MAX_PERSON_AREA


def _center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _draw(image: np.ndarray, box: tuple[float, float, float, float], identity: str) -> None:
    color = IDENTITY_COLORS.get(identity, (0, 255, 0))
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    (text_w, text_h), _ = cv2.getTextSize(identity, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(image, (x1, max(0, y1 - text_h - 8)), (x1 + text_w + 6, y1), color, -1)
    cv2.putText(image, identity, (x1 + 3, max(text_h + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


def _player_seed(instance_id: str, box: tuple[float, float, float, float]) -> HumanSeedEvidence:
    return HumanSeedEvidence(instance_id, "player", 0.9, 12, 0.8, box, "in_court", False)


def _board_seed(instance_id: str, box: tuple[float, float, float, float]) -> HumanSeedEvidence:
    return HumanSeedEvidence(instance_id, "board", 0.95, 0, 0.0, box, "boards", True)


def _atom_seeds(window_atoms: dict[str, tuple[str, ...]]) -> dict[str, HumanSeedEvidence]:
    dummy = (10.0, 20.0, 40.0, 120.0)
    seeds = {atom: _player_seed(atom, dummy) for atoms in window_atoms.values() for atom in atoms}
    for atom_id in REJECTED_ATOMS:
        seeds[atom_id] = _board_seed(atom_id, (420.0, 30.0, 540.0, 130.0))
    return seeds


def _load_tracklets(path: Path) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    by_frame: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("cls") != "player":
            continue
        box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
        if not _reasonable(box):
            continue
        by_frame.setdefault(int(row["frame_idx"]), []).append((int(row["tracklet_id"]), box))
    return by_frame


def _active_window(frame_idx: int) -> str:
    return next(name for name, start, end in ACTIVE if start <= frame_idx <= end)


def _desc(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    return jersey_histogram(image, {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})


def _displacement(
    previous: dict[str, tuple[float, float, float, float]],
    key: str,
    box: tuple[float, float, float, float],
) -> float:
    last = previous.get(key)
    if last is None:
        return 8.0
    left, right = _center(last), _center(box)
    return float(((left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2) ** 0.5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--pipeline-report", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--early", required=True, type=Path)
    parser.add_argument("--basket", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    windows: dict[str, tuple[str, ...]] = {}
    boxes_by_window: dict[str, dict[tuple[int, int], tuple[int, int, int, int]]] = {}
    for name, directory in (
        ("early", args.early),
        ("basket", args.basket),
        ("late1", args.late1),
        ("late2", args.late2),
    ):
        _meta, boxes, atom_ids = load_window_boxes(directory / "manifest.json", directory / "masks.npz")
        windows[name] = atom_ids
        boxes_by_window[name] = boxes

    pipeline_links = load_linked_pairs(args.pipeline_report)
    links = pipeline_links + tuple(
        pair for pair in OWNER_CONFIRMED_LINKS if pair not in pipeline_links
    )
    assignment, rejected = bootstrap_gated_hold_assignment(
        windows,
        links,
        window_order=("early", "basket", "late1", "late2"),
        mint_new_identities_in=("early", "basket"),
        atom_seeds=_atom_seeds(windows),
    )
    lookup = identity_lookup(assignment)
    if lookup.get("late1-3") is None:
        raise ValueError("late1-3 must inherit the early-8 identity")
    if any(lookup.get(atom) is not None for atom in REJECTED_ATOMS):
        raise ValueError("rejected non-player atom received an identity")
    if any(label in assignment.minted_identities for label in ("P11", "P12", "P14", "P15")):
        raise ValueError("state machine minted a forbidden identity")
    display_of = {
        lookup[atom]: label
        for atom, label in EARLY_DISPLAY.items()
        if lookup.get(atom) is not None
    }
    if len(display_of) != len(set(display_of.values())):
        raise ValueError("display remapping is not one-to-one")

    frames = read_video_frames(args.video, 0, 299)
    tracklets = _load_tracklets(args.tracklets)
    states = identities_from_assignment(assignment)
    previous_boxes: dict[str, tuple[float, float, float, float]] = {}
    lifetime_motion: dict[str, float] = {}
    observation_count: dict[str, int] = {}

    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-state-machine.mp4"
    h264 = args.output / "test9-window-owner-hold-state-machine-h264.mp4"
    height, width = next(iter(frames.values())).shape[:2]
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {raw}")
    overlay_rows: list[dict[str, object]] = []
    try:
        for frame_idx in range(300):
            window_id = _active_window(frame_idx)
            image = frames[frame_idx]
            instances: list[HoldPersonInstance] = []
            for atom_id in windows[window_id]:
                atom = int(atom_id.split("-", 1)[1])
                box = boxes_by_window[window_id].get((frame_idx, atom))
                if box is None:
                    continue
                box_f = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                seed = (
                    _board_seed(atom_id, box_f)
                    if atom_id in REJECTED_ATOMS
                    else _player_seed(atom_id, box_f)
                )
                if atom_id not in REJECTED_ATOMS and not _reasonable(box_f):
                    continue
                key = f"sam:{atom_id}"
                step = 0.0 if key not in previous_boxes else _displacement(previous_boxes, key, box_f)
                lifetime_motion[key] = max(lifetime_motion.get(key, 0.0), step)
                observation_count[key] = observation_count.get(key, 0) + 1
                instances.append(
                    HoldPersonInstance(
                        key,
                        box_f,
                        seed,
                        step,
                        None if atom_id in REJECTED_ATOMS else _desc(image, box_f),
                        atom_id,
                        lifetime_motion[key],
                        observation_count[key],
                    )
                )
                previous_boxes[key] = box_f
            used_centers = {_center(row.bbox) for row in instances}
            for track_id, box in tracklets.get(frame_idx, []):
                center = _center(box)
                if any(abs(center[0] - other[0]) < 16 and abs(center[1] - other[1]) < 16 for other in used_centers):
                    continue
                key = f"trk:{track_id}"
                step = 0.0 if key not in previous_boxes else _displacement(previous_boxes, key, box)
                lifetime_motion[key] = max(lifetime_motion.get(key, 0.0), step)
                observation_count[key] = observation_count.get(key, 0) + 1
                instances.append(
                    HoldPersonInstance(
                        key,
                        box,
                        _player_seed(key, box),
                        step,
                        _desc(image, box),
                        None,
                        lifetime_motion[key],
                        observation_count[key],
                    )
                )
                previous_boxes[key] = box
                used_centers.add(center)
            states = tuple(
                HoldIdentityState(
                    state.identity_id,
                    state.last_box,
                    state.last_frame,
                    state.appearance,
                    current_atom_for_identity(assignment, state.identity_id, window_id) or state.source_atom_id,
                    state.status,
                    state.reason,
                    state.instance_id,
                    state.bbox,
                )
                for state in states
            )
            result = step_hold_identity_frame(states, HoldFrameInput(frame_idx, window_id, tuple(instances)))
            states = result.identities
            canvas = image.copy()
            for row in states:
                if row.bbox is None:
                    continue
                label = display_of.get(row.identity_id, row.identity_id)
                _draw(canvas, row.bbox, label)
                overlay_rows.append(
                    {
                        "frame_idx": frame_idx,
                        "identity_id": label,
                        "status": row.status,
                        "reason": row.reason,
                        "bbox": [round(v, 1) for v in row.bbox],
                    }
                )
            cv2.putText(canvas, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(canvas)
    finally:
        writer.release()

    _encode_h264(raw, h264)
    assignments_path = args.output / "assignments.jsonl"
    assignments_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in overlay_rows), encoding="utf-8"
    )
    counts = {
        label: sum(row["identity_id"] == label for row in overlay_rows)
        for label in ("P03", "P04", "P09", "P11", "P12", "P14", "P15")
    }
    report = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "physical_identity_claimed": False,
        "production_promotion_allowed": False,
        "test10_opened": False,
        "window_policy": "hold_identity_state_machine",
        "owner_confirmed_links": [list(pair) for pair in OWNER_CONFIRMED_LINKS],
        "rejected_atoms": sorted(REJECTED_ATOMS),
        "minted_identities": list(assignment.minted_identities),
        "pending_unlinked_atoms": list(assignment.pending_unlinked_atoms),
        "rejected_non_player_atoms": list(rejected),
        "counts": counts,
        "physical_owner_review": None,
        "owner_review_status": "pending",
        "baseline": "outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4",
    }
    report_path = args.output / "report.json"
    _write_json(report_path, report)
    _write_json(
        args.output / "manifest.json",
        {
            "advisory_only": True,
            "test10_opened": False,
            "source_video": str(args.video),
            "output_video": str(h264),
            "inputs": {
                "pipeline_report": {"path": str(args.pipeline_report), "sha256": _sha256(args.pipeline_report)},
                "video": {"path": str(args.video), "sha256": _sha256(args.video)},
                "tracklets": {"path": str(args.tracklets), "sha256": _sha256(args.tracklets)},
            },
            "outputs": {
                "report": {"path": str(report_path), "sha256": _sha256(report_path)},
                "assignments": {"path": str(assignments_path), "sha256": _sha256(assignments_path)},
                "video_h264": {"path": str(h264), "sha256": _sha256(h264)},
            },
        },
    )
    print(json.dumps({"counts": counts, "pending": report["pending_unlinked_atoms"], "minted": report["minted_identities"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
