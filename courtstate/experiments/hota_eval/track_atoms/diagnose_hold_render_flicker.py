"""Flicker diagnostic for hold v11: replay the decision path without rendering.

Per frame and identity, record: SAM mask box presence, geometry-gate result,
state-machine status/reason, and whether the box was drawn. Every box gap in
v11's assignments.jsonl must be attributable to an explicit reason row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from hold_identity_state_machine import (
    HoldFrameInput,
    HoldPersonInstance,
    bootstrap_gated_hold_assignment,
    current_atom_for_identity,
    identities_from_assignment,
    step_hold_identity_frame,
)
from run_hold_identity_state_machine_video import (
    ACTIVE,
    EARLY_DISPLAY,
    OWNER_CONFIRMED_LINKS,
    REJECTED_ATOMS,
    _active_window,
    _atom_seeds,
    _board_seed,
    _center,
    _desc,
    _displacement,
    _load_tracklets,
    _player_seed,
    _reasonable,
)
from run_hold_window_review_video import load_linked_pairs, load_window_boxes


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_frames_sequential(video: Path, frame_end: int) -> dict[int, np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    try:
        frames: dict[int, np.ndarray] = {}
        for frame_idx in range(frame_end + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError("incomplete materialization window")
            frames[frame_idx] = image
        return frames
    finally:
        cap.release()


def _geometry_fail(box: tuple[float, float, float, float] | None) -> str | None:
    if box is None:
        return "mask_missing"
    width, height = box[2] - box[0], box[3] - box[1]
    if width < 20:
        return "too_narrow"
    if width > 160:
        return "too_wide"
    if height < 80:
        return "too_short"
    if height > 250:
        return "too_tall"
    if width * height > 22000:
        return "too_big_area"
    return None


def _bucket(length: int) -> str:
    if length <= 3:
        return str(length)
    if length <= 10:
        return "4-10"
    return ">10"


def _gaps(drawn: dict[int, bool]) -> list[dict[str, object]]:
    frames = sorted(f for f, ok in drawn.items() if ok)
    if not frames:
        return []
    out: list[dict[str, object]] = []
    start = None
    for f in range(frames[0], frames[-1] + 1):
        if not drawn.get(f, False):
            if start is None:
                start = f
        elif start is not None:
            out.append({"start": start, "end": f - 1, "length": f - start})
            start = None
    if start is not None:
        out.append({"start": start, "end": frames[-1], "length": frames[-1] - start + 1})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--pipeline-report", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--early", required=True, type=Path)
    parser.add_argument("--basket", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--reference-assignments", required=True, type=Path,
                        help="v11 assignments.jsonl to verify the replay against")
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
    from hold_window_identity_assignment import identity_lookup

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

    frames = _read_frames_sequential(args.video, 299)
    tracklets = _load_tracklets(args.tracklets)
    states = identities_from_assignment(assignment)
    previous_boxes: dict[str, tuple[float, float, float, float]] = {}
    lifetime_motion: dict[str, float] = {}
    observation_count: dict[str, int] = {}

    args.output.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    drawn_replay: dict[str, dict[int, bool]] = {}
    mask_sim: dict[str, dict[int, bool]] = {}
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
            from hold_identity_state_machine import HoldIdentityState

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
            result = step_hold_identity_frame(
                states, HoldFrameInput(frame_idx, window_id, tuple(instances))
            )
            states = result.identities
            for state, passed in zip(states, states):
                label = display_of.get(state.identity_id, state.identity_id)
                atom = state.source_atom_id
                if atom is not None and atom.startswith(window_id + "-"):
                    box = boxes_by_window[window_id].get((frame_idx, int(atom.split("-", 1)[1])))
                    box_f = tuple(float(v) for v in box) if box is not None else None
                    geom = _geometry_fail(box_f)
                else:
                    box_f = None
                    geom = "no_atom_in_active_window"
                drawn = state.bbox is not None
                rows.append(
                    {
                        "frame_idx": frame_idx,
                        "window_id": window_id,
                        "identity_id": label,
                        "atom_id": atom,
                        "mask_box_present": box_f is not None,
                        "geometry_fail": geom,
                        "sm_status": state.status,
                        "sm_reason": state.reason,
                        "drawn": drawn,
                        "bbox": [round(v, 1) for v in state.bbox] if drawn else None,
                    }
                )
                drawn_replay.setdefault(label, {})[frame_idx] = drawn
                mask_sim.setdefault(label, {})[frame_idx] = box_f is not None
    finally:
        per_frame_path = args.output / "per_frame.jsonl"
        per_frame_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
        )

    reference: dict[int, set[str]] = {}
    for line in args.reference_assignments.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            reference.setdefault(int(row["frame_idx"]), set()).add(row["identity_id"])
    replay_sets: dict[int, set[str]] = {}
    for row in rows:
        if row["drawn"]:
            replay_sets.setdefault(int(row["frame_idx"]), set()).add(row["identity_id"])
    mismatched = sorted(
        f for f in range(300) if reference.get(f, set()) != replay_sets.get(f, set())
    )

    gap_table: list[dict[str, object]] = []
    reason_totals: dict[str, int] = {}
    for label in sorted(drawn_replay):
        drawn = drawn_replay[label]
        rows_by_frame = {int(r["frame_idx"]): r for r in rows if r["identity_id"] == label}
        for gap in _gaps(drawn):
            reasons = sorted(
                {
                    str(rows_by_frame[f]["geometry_fail"] or rows_by_frame[f]["sm_reason"])
                    for f in range(gap["start"], gap["end"] + 1)
                    if f in rows_by_frame
                }
            )
            gap_table.append(
                {
                    "identity_id": label,
                    "start": gap["start"],
                    "end": gap["end"],
                    "length": gap["length"],
                    "bucket": _bucket(gap["length"]),
                    "reasons": reasons,
                }
            )
            for reason in reasons:
                reason_totals[reason] = reason_totals.get(reason, 0) + 1

    sim_gaps: list[dict[str, object]] = []
    for label in sorted(mask_sim):
        for gap in _gaps(mask_sim[label]):
            sim_gaps.append(
                {
                    "identity_id": label,
                    "start": gap["start"],
                    "end": gap["end"],
                    "length": gap["length"],
                    "bucket": _bucket(gap["length"]),
                }
            )

    strobe_v11 = sum(1 for g in gap_table if g["length"] <= 3)
    strobe_sim = sum(1 for g in sim_gaps if g["length"] <= 3)
    empty_v11 = sorted(f for f in range(300) if not replay_sets.get(f))
    empty_sim = sorted(f for f in range(300) if not any(mask_sim[l].get(f) for l in mask_sim))

    report = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "test10_opened": False,
        "reference": str(args.reference_assignments),
        "replay_frames_mismatched_with_v11": mismatched,
        "gaps_v11_total": len(gap_table),
        "gaps_v11_short_le3": strobe_v11,
        "gap_reason_totals": dict(sorted(reason_totals.items(), key=lambda kv: -kv[1])),
        "gap_table": gap_table,
        "simulated_contract": "draw when the identity's active-window atom has a SAM mask box, regardless of geometry; window swaps still create structural gaps",
        "gaps_sim_total": len(sim_gaps),
        "gaps_sim_short_le3": strobe_sim,
        "gaps_sim_table": sim_gaps,
        "empty_frames_v11": empty_v11,
        "empty_frames_sim": empty_sim,
        "per_frame_rows": len(rows),
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "advisory_only": True,
        "test10_opened": False,
        "diagnostic_only": True,
        "inputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in (
                ("pipeline_report", args.pipeline_report),
                ("video", args.video),
                ("tracklets", args.tracklets),
                ("reference_assignments", args.reference_assignments),
            )
        },
        "outputs": {
            "report": {"path": str(report_path), "sha256": _sha256(report_path)},
            "per_frame": {"path": str(per_frame_path), "sha256": _sha256(per_frame_path)},
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "replay_mismatched_frames": len(mismatched),
                "gaps_v11": len(gap_table),
                "strobe_le3_v11": strobe_v11,
                "gap_reason_totals": report["gap_reason_totals"],
                "gaps_sim": len(sim_gaps),
                "strobe_le3_sim": strobe_sim,
                "empty_v11": len(empty_v11),
                "empty_sim": len(empty_sim),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
