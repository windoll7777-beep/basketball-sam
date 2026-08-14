"""v17: owner-directed return to the v2 contract with production track boxes.

Owner review of v13-v16 ("还是大小跳...你用之前的...接轨道的不能用起来吗")
rejected further mask-box tuning: SAM mask extents wobble frame to frame and
sometimes cover the wrong region. The window seeds turn out to be exact
production tracker boxes (IoU=1.00), so each atom already maps to a
tracklet obj_id. This runner keeps the v2-era identity/hold structure and
draws, per atom, ONE consistent box source:

- track coverage >= 0.6 of the window: tracker boxes only (tight, size
  stable); missing frames fall back to the v12+ hold-hysteresis, never to
  mask boxes (mixing sources caused size jumps).
- otherwise: v2 raw whole-mask bbox, ungated, exactly as the accepted
  baseline drew them.

Pending unlinked atoms are drawn as "?" under the same rule.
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
TRACK_COVERAGE_MIN = 0.6
SEED_MATCH_IOU_MIN = 0.9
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


def _load_track_boxes(
    tracks: dict[int, dict[int, tuple[int, int, int, int]]],
    manifest_path: Path,
    masks_path: Path,
) -> tuple[dict[tuple[int, int], tuple[int, int, int, int]], dict[str, str]]:
    """Per (frame, atom) boxes from one consistent source per atom.

    Atoms whose mapped production track covers >= TRACK_COVERAGE_MIN of the
    window use tracker boxes only; all other atoms use the v2 raw
    whole-mask bbox. Returns boxes plus the per-atom source map.
    """
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    start, end = int(meta["start"]), int(meta["end"])
    seed_frame = int(meta["seed_frame"])
    archive = np.load(masks_path)
    mask_raw: dict[int, dict[int, tuple[int, int, int, int]]] = {}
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
        mask_raw.setdefault(atom, {})[frame_idx] = (
            int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
        )
    boxes: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    sources: dict[str, str] = {}
    span = end - start + 1
    for seed in meta.get("seeds", []):
        atom = int(seed["anon_id"])
        best: tuple[int, float] | None = None
        for obj_id, frames in tracks.items():
            tb = frames.get(seed_frame)
            if tb is None:
                continue
            x1, y1 = max(seed["bbox"][0], tb[0]), max(seed["bbox"][1], tb[1])
            x2, y2 = min(seed["bbox"][2], tb[2]), min(seed["bbox"][3], tb[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            ua = (seed["bbox"][2] - seed["bbox"][0]) * (seed["bbox"][3] - seed["bbox"][1])
            ua += (tb[2] - tb[0]) * (tb[3] - tb[1]) - inter
            iou = inter / ua if ua > 0 else 0.0
            if best is None or iou > best[1]:
                best = (obj_id, iou)
        if best is not None and best[1] >= SEED_MATCH_IOU_MIN:
            obj_id = best[0]
            covered = [f for f in tracks[obj_id] if start <= f <= end]
            if len(covered) >= TRACK_COVERAGE_MIN * span:
                for f in covered:
                    boxes[(f, atom)] = tuple(int(v) for v in tracks[obj_id][f])
                sources[f"{manifest_path.parent.name}-{atom}"] = (
                    f"track:obj{obj_id}:{len(covered)}/{span}"
                )
                continue
        for f, box in mask_raw.get(atom, {}).items():
            boxes[(f, atom)] = box
        sources[f"{manifest_path.parent.name}-{atom}"] = "mask:v2_raw"
    return boxes, sources


def load_player_tracks(tracks_path: Path) -> dict[int, dict[int, tuple[int, int, int, int]]]:
    tracks: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for line in tracks_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("cls") != "player":
            continue
        tracks.setdefault(int(row["obj_id"]), {})[int(row["frame_idx"])] = (
            int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
        )
    return tracks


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
    parser.add_argument("--tracks", required=True, type=Path)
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

    _reject_sealed(str(args.tracks))
    player_tracks = load_player_tracks(args.tracks)
    windows: dict[str, tuple[str, ...]] = {}
    boxes_by_window: dict[str, dict[tuple[int, int], tuple[int, int, int, int]]] = {}
    atom_sources: dict[str, str] = {}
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
        boxes, sources = _load_track_boxes(
            player_tracks, directory / "manifest.json", directory / "masks.npz"
        )
        boxes_by_window[name] = boxes
        atom_sources.update(sources)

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
    raw = args.output / "test9-window-owner-hold-v17.mp4"
    h264 = args.output / "test9-window-owner-hold-v17-h264.mp4"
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
    report = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "physical_identity_claimed": False,
        "production_promotion_allowed": False,
        "test10_opened": False,
        "window_policy": "hold_v17_track_boxes_v2_fallback",
        "rendering_contract": {
            "box_source": f"per atom: production tracker box if mapped track covers >= {TRACK_COVERAGE_MIN} of the window, else v2 raw whole-mask bbox (ungated)",
            "seed_track_match": f"IoU >= {SEED_MATCH_IOU_MIN} at the window seed frame",
            "no_source_mixing": "an atom never mixes tracker and mask boxes within a window (mixing caused size jumps)",
            "draw": "box present for the active-window atom",
            "hide_after_consecutive_missing": HIDE_AFTER_CONSECUTIVE_MISSING,
            "hysteresis_reset": "window change",
            "pending_atoms_drawn_as": "? (no identity minted)",
            "tracklet_boxes_used": True,
        },
        "atom_box_sources": dict(sorted(atom_sources.items())),
        "owner_confirmed_links": [list(pair) for pair in OWNER_CONFIRMED_LINKS],
        "rejected_atoms": sorted(REJECTED_ATOMS),
        "minted_identities": list(assignment.minted_identities),
        "pending_unlinked_atoms": list(pending_atoms),
        "rejected_non_player_atoms": list(rejected),
                "counts": counts,
        "pending_box_frames": pending_rows,
        "held_hysteresis_frames": held_frames,
        "empty_frames": empty_frames,
        "physical_owner_review": None,
        "owner_review_status": "pending",
        "baseline": "outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4",
        "prior_version": "outputs/test9-safety-gated-anonymous-video-v16",
        "owner_feedback_addressed": "owner rejected v13-v16 mask-box tuning (size jumps, sudden wrong boxes); boxes now come from the production tracker each atom was seeded from, with v2 raw mask boxes only for low-coverage atoms",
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
                "tracks": {"path": str(args.tracks), "sha256": _sha256(args.tracks)},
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
                "atom_sources": dict(sorted(atom_sources.items())),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
