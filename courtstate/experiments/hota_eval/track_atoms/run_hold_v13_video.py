"""v13: v12 rendering contract with component-tightened boxes and pending atoms drawn.

Box extraction takes the largest connected component of each SAM mask and
requires it to dominate the mask area (>= 0.5) and exceed a minimum area;
fragmented noise masks count as no observation that frame and fall back to the
hide-hysteresis instead of being drawn as inflated boxes. Unlinked late-window
atoms are drawn with a neutral "?" label instead of being hidden or minting
wrong new identities.
"""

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

from hold_identity_state_machine import (
    bootstrap_gated_hold_assignment,
    current_atom_for_identity,
    identities_from_assignment,
)
from hold_window_identity_assignment import identity_lookup
from materialize_window_joint_ownership_video import IDENTITY_COLORS
from run_hold_identity_state_machine_video import (
    EARLY_DISPLAY,
    OWNER_CONFIRMED_LINKS,
    REJECTED_ATOMS,
    _active_window,
    _atom_seeds,
)
from run_hold_window_review_video import load_linked_pairs


HIDE_AFTER_CONSECUTIVE_MISSING = 3
MIN_COMPONENT_AREA_PX = 500
MIN_COMPONENT_DOMINANCE = 0.5
PENDING_COLOR = (200, 200, 200)
COUNTED_LABELS = ("P03", "P04", "P09", "P11", "P12", "P14", "P15")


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


def load_window_component_boxes(
    manifest_path: Path, masks_path: Path
) -> tuple[dict[tuple[int, int], tuple[int, int, int, int]], dict[tuple[int, int], str]]:
    """Largest-component bbox per (frame, atom) plus an invalid-reason map."""
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    start = int(meta["start"])
    archive = np.load(masks_path)
    boxes: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    invalid: dict[tuple[int, int], str] = {}
    for key in archive.files:
        frame_s, atom_s = key.split("_")
        frame_idx = start + int(frame_s[1:])
        atom = int(atom_s[1:])
        mask = np.asarray(archive[key], dtype=bool)
        if not mask.any():
            invalid[(frame_idx, atom)] = "mask_empty"
            continue
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8
        )
        largest = max(range(1, count), key=lambda i: stats[i, 4])
        x, y, w, h, area = (int(v) for v in stats[largest])
        total = int(mask.sum())
        if area < MIN_COMPONENT_AREA_PX:
            invalid[(frame_idx, atom)] = "component_too_small"
            continue
        if area < MIN_COMPONENT_DOMINANCE * total:
            invalid[(frame_idx, atom)] = "mask_fragmented"
            continue
        boxes[(frame_idx, atom)] = (x, y, x + w, y + h)
    return boxes, invalid


def _draw(image, box, label: str, color) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(image, (x1, max(0, y1 - text_h - 8)), (x1 + text_w + 6, y1), color, -1)
    cv2.putText(image, label, (x1 + 3, max(text_h + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


def _iter_video_frames(video: Path, frame_end: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    try:
        for frame_idx in range(frame_end + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError("incomplete materialization window")
            yield frame_idx, image
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--pipeline-report", required=True, type=Path)
    parser.add_argument("--early", required=True, type=Path)
    parser.add_argument("--basket", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--frame-end", type=int, default=299)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    windows: dict[str, tuple[str, ...]] = {}
    boxes_by_window: dict[str, dict[tuple[int, int], tuple[int, int, int, int]]] = {}
    invalid_by_window: dict[str, dict[tuple[int, int], str]] = {}
    for name, directory in (
        ("early", args.early),
        ("basket", args.basket),
        ("late1", args.late1),
        ("late2", args.late2),
    ):
        meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        atoms = sorted(
            {
                int(key.split("_")[1][1:])
                for key in np.load(directory / "masks.npz").files
            }
        )
        windows[name] = tuple(f"{name}-{atom}" for atom in atoms)
        boxes, invalid = load_window_component_boxes(
            directory / "manifest.json", directory / "masks.npz"
        )
        boxes_by_window[name] = boxes
        invalid_by_window[name] = invalid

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
    identities = tuple(state.identity_id for state in identities_from_assignment(assignment))
    pending_atoms = tuple(assignment.pending_unlinked_atoms)

    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-v13.mp4"
    h264 = args.output / "test9-window-owner-hold-v13-h264.mp4"
    overlay_rows: list[dict[str, object]] = []
    last_box: dict[str, tuple[int, int, int, int]] = {}
    last_window: dict[str, str] = {}
    missing_streak: dict[str, int] = {}
    held_frames = 0
    pending_rows = 0
    first = True
    writer = None
    try:
        for frame_idx, image in _iter_video_frames(args.video, args.frame_end):
            if first:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"cannot write {raw}")
                first = False
            window_id = _active_window(frame_idx)
            canvas = image.copy()
            slots: list[tuple[str, str, tuple[int, int, int, int] | None, bool]] = []
            for identity_id in identities:
                atom_id = current_atom_for_identity(assignment, identity_id, window_id)
                box = None
                if atom_id is not None and atom_id.startswith(window_id + "-"):
                    box = boxes_by_window[window_id].get(
                        (frame_idx, int(atom_id.split("-", 1)[1]))
                    )
                slots.append((identity_id, display_of.get(identity_id, identity_id), box, True))
            for atom_id in pending_atoms:
                if not atom_id.startswith(window_id + "-"):
                    continue
                box = boxes_by_window[window_id].get(
                    (frame_idx, int(atom_id.split("-", 1)[1]))
                )
                slots.append((atom_id, "?", box, False))
            for key, label, box, is_identity in slots:
                if box is not None:
                    missing_streak[key] = 0
                    last_box[key] = box
                    last_window[key] = window_id
                else:
                    missing_streak[key] = missing_streak.get(key, 0) + 1
                    if (
                        key in last_box
                        and last_window.get(key) == window_id
                        and missing_streak[key] < HIDE_AFTER_CONSECUTIVE_MISSING
                    ):
                        box = last_box[key]
                        held_frames += 1
                if box is None:
                    continue
                if is_identity:
                    _draw(canvas, box, label, IDENTITY_COLORS.get(label, (0, 255, 0)))
                else:
                    _draw(canvas, box, label, PENDING_COLOR)
                    pending_rows += 1
                overlay_rows.append(
                    {
                        "frame_idx": frame_idx,
                        "identity_id": label,
                        "atom_id": None if is_identity else key,
                        "bbox": [round(float(v), 1) for v in box],
                        "role": "identity" if is_identity else "pending",
                    }
                )
            cv2.putText(canvas, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()

    _encode_h264(raw, h264)
    assignments_path = args.output / "assignments.jsonl"
    assignments_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in overlay_rows), encoding="utf-8"
    )
    counts = {
        label: sum(row["identity_id"] == label for row in overlay_rows)
        for label in COUNTED_LABELS
    }
    identity_rows = [row for row in overlay_rows if row["role"] == "identity"]
    drawn_by_frame: dict[int, int] = {}
    for row in identity_rows:
        drawn_by_frame[int(row["frame_idx"])] = drawn_by_frame.get(int(row["frame_idx"]), 0) + 1
    empty_frames = [f for f in range(args.frame_end + 1) if f not in drawn_by_frame]
    invalid_reasons: dict[str, dict[str, int]] = {}
    for window_id, invalid in invalid_by_window.items():
        reasons: dict[str, int] = {}
        for reason in invalid.values():
            reasons[reason] = reasons.get(reason, 0) + 1
        invalid_reasons[window_id] = dict(sorted(reasons.items()))
    report = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "physical_identity_claimed": False,
        "production_promotion_allowed": False,
        "test10_opened": False,
        "window_policy": "hold_v13_component_boxes_pending_drawn",
        "rendering_contract": {
            "box": "largest connected component bbox; component area >= 500 px and >= 0.5 of mask area",
            "draw": "component box present for the active-window atom",
            "hide_after_consecutive_missing": HIDE_AFTER_CONSECUTIVE_MISSING,
            "hysteresis_reset": "window change",
            "pending_atoms_drawn_as": "? (no identity minted)",
            "tracklet_boxes_used": False,
        },
        "owner_confirmed_links": [list(pair) for pair in OWNER_CONFIRMED_LINKS],
        "rejected_atoms": sorted(REJECTED_ATOMS),
        "minted_identities": list(assignment.minted_identities),
        "pending_unlinked_atoms": list(pending_atoms),
        "rejected_non_player_atoms": list(rejected),
        "invalid_mask_reasons": invalid_reasons,
        "counts": counts,
        "pending_box_frames": pending_rows,
        "held_hysteresis_frames": held_frames,
        "empty_frames": empty_frames,
        "physical_owner_review": None,
        "owner_review_status": "pending",
        "baseline": "outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4",
        "diagnostic": "outputs/test9-hold-render-flicker-diagnostic-v1/report.json",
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
            },
            "outputs": {
                "report": {"path": str(report_path), "sha256": _sha256(report_path)},
                "assignments": {"path": str(assignments_path), "sha256": _sha256(assignments_path)},
                "video_h264": {"path": str(h264), "sha256": _sha256(h264)},
            },
        },
    )
    print(
        json.dumps(
            {
                "counts": counts,
                "pending_box_frames": pending_rows,
                "held_frames": held_frames,
                "empty_frames": len(empty_frames),
                "invalid_masks": invalid_reasons,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
