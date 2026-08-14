"""v16: v15 contract with adaptive size reference and growth-only height gate.

v15 defect found in review: the expanding-median height reference deadlocked
when a player's apparent size changed mid-window (walked away), hiding P05
for 29 consecutive frames. The reference is now a trailing median over the
last TRAIL_HEIGHTS aspect-passing frames (updated every person-shaped frame),
and only abnormal GROWTH is gated; shrinking is a legitimate depth change.

Owner review history that shaped this contract:

- v2 (whole-mask bbox, always drawn) was accepted as stable; in particular
  the #8 foreground player really is ~380px tall, so absolute size gates
  reject the true person. Boxes must therefore be gated relative to each
  atom's own size history, not against global person bounds.
- v12 drew the identical boxes and was rejected for a few runaway frames
  (e.g. 601x426), so outliers need gating: aspect (wider than tall) and
  >1.6x the atom's reference height are treated as no observation.
- v13's largest-component policy sliced sparse single-person masks into
  darting partial boxes; v14's spread classification flapped. Whole-mask
  bbox is the stable choice; gates plus a 2-frame hold replace erasing.

Gated frames hold the last good box for up to HOLD_CONSECUTIVE frames,
then the slot-level hysteresis (v12/v13) takes over. Unlinked late-window
atoms are still drawn as "?" without minting identities.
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
MIN_PERSON_H = 60
MAX_ASPECT_W_OVER_H = 0.95
REL_HEIGHT_MAX = 1.6
TRAIL_HEIGHTS = 12
MAX_CENTER_JUMP_PX = 120
JUMP_COMPARE_SPAN = 5
BOX_HOLD_CONSECUTIVE = 2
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


def load_window_person_gated_boxes(
    manifest_path: Path, masks_path: Path
) -> tuple[dict[tuple[int, int], tuple[int, int, int, int]], dict[tuple[int, int], str]]:
    """Whole-mask bbox per (frame, atom) with person-relative outlier gating.

    Returns the box map (gated frames hold the last good box for up to
    BOX_HOLD_CONSECUTIVE frames) and a reason map for skipped frames.
    """
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    start, end = int(meta["start"]), int(meta["end"])
    archive = np.load(masks_path)
    raw: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for key in archive.files:
        frame_s, atom_s = key.split("_")
        frame_idx = start + int(frame_s[1:])
        atom = int(atom_s[1:])
        if frame_idx < start or frame_idx > end:
            continue
        mask = np.asarray(archive[key], dtype=bool)
        if not mask.any():
            continue
        ys, xs = np.where(mask)
        raw.setdefault(atom, {})[frame_idx] = (
            int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
        )
    boxes: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    invalid: dict[tuple[int, int], str] = {}
    for atom, frames in raw.items():
        trail: list[int] = []
        last_shape: tuple[int, int, int, int] | None = None
        last_shape_frame: int | None = None
        last_good: tuple[int, int, int, int] | None = None
        streak = 0
        for frame_idx in sorted(frames):
            box = frames[frame_idx]
            w = box[2] - box[0]
            h = box[3] - box[1]
            reason = None
            if h < MIN_PERSON_H:
                reason = "too_short"
            elif w > MAX_ASPECT_W_OVER_H * h:
                reason = "wider_than_tall"
            else:
                trail.append(h)
                trail = trail[-TRAIL_HEIGHTS:]
                if len(trail) >= 3 and h > REL_HEIGHT_MAX * float(np.median(trail[:-1])):
                    reason = "height_growth_out_of_reference"
                elif (
                    last_shape is not None
                    and frame_idx - last_shape_frame <= JUMP_COMPARE_SPAN
                ):
                    pcx, pcy = (last_shape[0] + last_shape[2]) / 2, (last_shape[1] + last_shape[3]) / 2
                    ccx, ccy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if max(abs(ccx - pcx), abs(ccy - pcy)) > MAX_CENTER_JUMP_PX:
                        reason = "center_jump"
            if reason is None:
                boxes[(frame_idx, atom)] = box
                last_shape = box
                last_shape_frame = frame_idx
                last_good = box
                streak = 0
                continue
            streak += 1
            if last_good is not None and streak <= BOX_HOLD_CONSECUTIVE:
                boxes[(frame_idx, atom)] = last_good
            else:
                invalid[(frame_idx, atom)] = reason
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
        boxes, invalid = load_window_person_gated_boxes(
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
    raw = args.output / "test9-window-owner-hold-v16.mp4"
    h264 = args.output / "test9-window-owner-hold-v16-h264.mp4"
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
        "window_policy": "hold_v16_whole_mask_adaptive_gated",
        "rendering_contract": {
            "box": "whole-mask bbox (v2-equivalent)",
            "gate_aspect": f"w <= {MAX_ASPECT_W_OVER_H} * h",
            "gate_height": f"h >= {MIN_PERSON_H}px absolute; growth > {REL_HEIGHT_MAX} x trailing median of last {TRAIL_HEIGHTS} person-shaped frames rejected; shrinking allowed (depth change)",
            "gate_jump": f"box center within {MAX_CENTER_JUMP_PX}px of previous person-shaped box within {JUMP_COMPARE_SPAN} frames",
            "box_hold": f"gated frames redraw last good box for up to {BOX_HOLD_CONSECUTIVE} frames",
            "draw": "gated box present for the active-window atom",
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
        "prior_version": "outputs/test9-safety-gated-anonymous-video-v15",
        "owner_feedback_addressed": "v15 P05 vanished 29 frames in basket window (deadlocked expanding-median reference after legit size change): trailing-median reference, growth-only height gate",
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
