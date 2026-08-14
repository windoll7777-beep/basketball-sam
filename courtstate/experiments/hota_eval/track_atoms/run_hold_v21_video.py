"""v21: v20 + detector-track gap bridging + non-player exclusion.

Changes over v20:

1. basket-8 is excluded from rendering and identity labeling. The owner
   identified it on 2026-08-14 as a courtside advertising board, not a player:
   its box sits at x[879-937] y[188-278] (top of frame, tiny) and barely moves
   for its whole F90-170 span. Consequence: one of the basket window's 10 seeds
   was spent on a non-player, which is exactly why the far player (early-8,
   P09) went unseeded in that window and re-emerged as a fresh identity.

2. Detector-track bridges fill true SAM data holes with real per-frame
   ByteTrack boxes (moving-person detections, not floor-pinned guesses).
   Boxes draw with banner+label but no mask tint (no mask exists):
     P03 <- obj17 F188-F209  (re-appears from behind the front player;
                              F171-187 only the merged obj13 box exists, left empty)
     P09 <- obj24 F111-F144  (frame-aligned with early-8@F110 [628-673] and
                              late1-3@F145 [396-458]; closes the gap fully)
   P04 gets no bridge: obj20 tracks basket-2 at mean 8.1px but dies at F168
   exactly when the player stops and turns; F171-202 has no honest box on him
   (obj15 follows P05's player, obj21 follows P08's until it hops at ~F203);
   the 7 questionable tail frames are not worth a possible wrong-person box.

Bridges only draw on frames where SAM drew nothing for that identity, so they
can never double-draw or override mask-based rendering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from anonymous_atom_window_pipeline import AtomWindow, audit_atom_window_pipeline
from run_hold_v18_video import (
    BANNER_H,
    BANNER_W,
    BOX_THICKNESS,
    TINT_ALPHA,
    V2_COLORS,
    _encode_h264,
    _reject_sealed,
    _sha256,
    _write_json,
    load_window_atoms,
)
from run_hold_v19_video import build_identity_labels_with_owner_links

OWNER_CONFIRMED_LINKS: tuple[tuple[str, str], ...] = (
    ("basket-1", "late2-8"),
    ("basket-2", "late2-1"),
    ("early-8", "late1-3"),
)

# Atom bases the owner identified as non-players; excluded everywhere.
OWNER_CONFIRMED_EXCLUSIONS: tuple[str, ...] = ("basket-8",)

# (representative atom base, detector obj_id, first frame, last frame)
DETECTOR_BRIDGES: tuple[tuple[str, int, int, int], ...] = (
    ("basket-1", 17, 188, 209),
    ("early-8", 24, 111, 144),
)


def load_detector_tracks(path: Path) -> dict[int, dict[int, tuple[int, int, int, int]]]:
    tracks: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tracks.setdefault(int(row["obj_id"]), {})[int(row["frame_idx"])] = (
            int(row["x1"]),
            int(row["y1"]),
            int(row["x2"]),
            int(row["y2"]),
        )
    return tracks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument(
        "--early",
        type=Path,
        default=Path("outputs/test9-same-anchor-boxonly-v2/early"),
    )
    parser.add_argument(
        "--basket",
        type=Path,
        default=Path("outputs/test9-same-anchor-boxonly-v2/basket"),
    )
    parser.add_argument(
        "--late1",
        type=Path,
        default=Path("outputs/test9-late-anchor-boxonly-v3/late1"),
    )
    parser.add_argument(
        "--late2",
        type=Path,
        default=Path("outputs/test9-late-anchor-boxonly-v3/late2"),
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        default=Path("outputs/test9-anchor-safe-v1/tracks.jsonl"),
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    specs = (
        ("early", args.early),
        ("basket", args.basket),
        ("late1", args.late1),
        ("late2", args.late2),
    )
    windows: list[AtomWindow] = []
    meta: dict[str, dict[str, object]] = {}
    archives: dict[str, np.lib.npyio.NpzFile] = {}
    for wid, directory in specs:
        window, m, z = load_window_atoms(directory)
        if OWNER_CONFIRMED_EXCLUSIONS:
            kept = tuple(
                a for a in window.atoms if a.atom_id.split(":r")[0].split(":s")[0] not in OWNER_CONFIRMED_EXCLUSIONS
            )
            window = AtomWindow(window.window_id, kept)
        if window.window_id != wid:
            raise ValueError(f"window id mismatch for {directory}: {window.window_id}")
        windows.append(window)
        meta[wid] = m
        archives[wid] = z

    result = audit_atom_window_pipeline(windows)
    obs_label, pending, identity_labels = build_identity_labels_with_owner_links(result, OWNER_CONFIRMED_LINKS)

    # Bridge identities resolve through any observation of the representative atom.
    rep_label: dict[str, str] = {}
    for (wid, atom, _frame), label in obs_label.items():
        base = atom.split(":r")[0].split(":s")[0]
        rep_label.setdefault(base, label)
    detector_tracks = load_detector_tracks(args.tracks)

    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-v21.mp4"
    h264 = args.output / "test9-window-owner-hold-v21-h264.mp4"
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {raw}")
    overlay_rows: list[dict[str, object]] = []
    fill_rows = 0
    bridge_rows = 0
    frame = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            active = [wid for wid, _ in specs if int(meta[wid]["start"]) <= frame <= int(meta[wid]["end"])]
            if active:
                overlay = img.copy()
                draw = []
                drawn_identities: set[str] = set()
                owning_window = active[0]
                for wid in active:
                    m = meta[wid]
                    z = archives[wid]
                    local = frame - int(m["start"])
                    for seed in m["seeds"]:
                        atom_num = int(seed["anon_id"])
                        atom = f"{wid}-{atom_num}"
                        if atom in OWNER_CONFIRMED_EXCLUSIONS:
                            continue
                        key = f"f{local}_a{atom_num}"
                        if key not in z or (wid, atom, frame) in pending:
                            continue
                        label = obs_label.get((wid, atom, frame))
                        mask = np.asarray(z[key], dtype=bool)
                        if label is None or not mask.any():
                            continue
                        # Earliest window holding this identity owns it; later
                        # windows only fill frames the owner leaves empty.
                        if label in drawn_identities:
                            continue
                        if wid != owning_window:
                            fill_rows += 1
                        drawn_identities.add(label)
                        color = V2_COLORS[(int(label[1:]) - 1) % len(V2_COLORS)]
                        overlay[mask] = color
                        ys, xs = np.where(mask)
                        draw.append((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1), label, color))
                        overlay_rows.append(
                            {
                                "frame_idx": frame,
                                "identity_id": label,
                                "atom_id": atom,
                                "fill": wid != owning_window,
                                "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                            }
                        )
                img = cv2.addWeighted(overlay, TINT_ALPHA, img, 1.0 - TINT_ALPHA, 0)
                # Detector bridges: real moving-person boxes where SAM has no
                # mask. Box + banner only; no tint because no mask exists.
                for rep_base, obj_id, f0, f1 in DETECTOR_BRIDGES:
                    if not (f0 <= frame <= f1):
                        continue
                    label = rep_label.get(rep_base)
                    if label is None or label in drawn_identities:
                        continue
                    box = detector_tracks.get(obj_id, {}).get(frame)
                    if box is None:
                        continue
                    drawn_identities.add(label)
                    bridge_rows += 1
                    color = V2_COLORS[(int(label[1:]) - 1) % len(V2_COLORS)]
                    draw.append((box[0], box[1], box[2], box[3], label, color))
                    overlay_rows.append(
                        {
                            "frame_idx": frame,
                            "identity_id": label,
                            "atom_id": f"bridge-obj{obj_id}",
                            "source": "detector_bridge",
                            "bbox": [float(v) for v in box],
                        }
                    )
                for x1, y1, x2, y2, label, color in draw:
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, BOX_THICKNESS)
                    cv2.rectangle(img, (x1, max(0, y1 - BANNER_H)), (x1 + BANNER_W, y1), color, -1)
                    cv2.putText(
                        img,
                        label,
                        (x1 + 4, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 0, 0),
                        2,
                        cv2.LINE_AA,
                    )
            cv2.putText(img, f"F{frame:03d}", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3, cv2.LINE_AA)
            writer.write(img)
            frame += 1
    finally:
        writer.release()
        cap.release()

    _encode_h264(raw, h264)
    assignments_path = args.output / "assignments.jsonl"
    assignments_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in overlay_rows),
        encoding="utf-8",
    )
    report = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "physical_identity_claimed": False,
        "production_promotion_allowed": False,
        "test10_opened": False,
        "window_policy": "per_identity_earliest_window_owns_with_hole_fill_plus_detector_bridge",
        "rendering_contract": {
            "cutout": "mask pixels tinted with identity color at alpha 0.28 (v2 contract)",
            "box": "whole-mask bbox rectangle thickness 4",
            "label": "color banner 72x30 above box, black text",
            "pending_observations": "skipped (not drawn)",
            "hole_fill": "later-window atoms may draw when no earlier active window drew that identity on the frame",
            "detector_bridge": "real ByteTrack boxes where SAM has no mask; box+banner only, no tint; never overrides a mask draw",
            "empty_gaps": "P03 F171-187 (only a merged detector box exists), P04 F171-209 (no honest box; obj20 dies F168 at the turn)",
        },
        "identity_engine": "audit_atom_window_pipeline union-find + owner_confirmed_links + owner_confirmed_exclusions (v21)",
        "owner_confirmed_links": [
            {"left": "basket-1", "right": "late2-8", "identity": "P03", "confirmed_by": "owner 2026-08-14"},
            {"left": "basket-2", "right": "late2-1", "identity": "P04", "confirmed_by": "owner 2026-08-14"},
            {"left": "early-8", "right": "late1-3", "identity": "P09", "confirmed_by": "owner 2026-08-14"},
        ],
        "owner_confirmed_exclusions": [
            {
                "atom": "basket-8",
                "reason": "owner identified as courtside advertising board, not a player (2026-08-14)",
                "evidence": "x[879-937] y[188-278], near-static F90-170, tiny far-corner box",
                "consequence": "basket window spent one of 10 seeds on a non-player; the far player (early-8/P09) went unseeded and re-emerged as a fresh identity",
            }
        ],
        "detector_bridges": [
            {
                "identity_rep": "basket-1",
                "obj_id": 17,
                "frames": [188, 209],
                "evidence": "obj17 F188-F261; obj17@F207 [486-579] ~ late2-8@F210 [482-553]; far-side y-profile",
            },
            {
                "identity_rep": "early-8",
                "obj_id": 24,
                "frames": [111, 144],
                "evidence": "obj24@F110 [625-688] ~ early-8@F110 [628-673]; frame-aligned with late1-3 F145-F210",
            },
        ],
        "identities": identity_labels,
        "pending_observation_count": len(pending),
        "observation_conservation": result.observation_conservation,
        "duplicate_right_assignments": result.duplicate_right_assignments,
        "linked_hard_motion_violations": result.linked_hard_motion_violations,
        "frames": frame,
        "hole_fill_rows": fill_rows,
        "detector_bridge_rows": bridge_rows,
        "handoffs": {
            "early_to_basket": 111,
            "basket_to_late1": 171,
            "late1_to_late2": 241,
        },
        "baseline": "outputs/test9-safety-gated-anonymous-video-v20",
        "lineage": "v20 - basket-8 (ad board) + detector bridges obj17/obj24",
        "owner_review_status": "pending",
    }
    report_path = args.output / "report.json"
    _write_json(report_path, report)
    inputs = {}
    for wid, directory in specs:
        for name in ("manifest.json", "masks.npz"):
            inputs[f"{wid}_{name.replace('.', '_')}"] = {
                "path": str(directory / name),
                "sha256": _sha256(directory / name),
            }
    inputs["tracks"] = {"path": str(args.tracks), "sha256": _sha256(args.tracks)}
    _write_json(
        args.output / "manifest.json",
        {
            "advisory_only": True,
            "test10_opened": False,
            "source_video": str(args.video),
            "source_video_sha256": _sha256(args.video),
            "output_video": str(h264),
            "output_video_sha256": _sha256(h264),
            "inputs": inputs,
            "outputs": {
                "report": {"path": str(report_path), "sha256": _sha256(report_path)},
                "assignments": {"path": str(assignments_path), "sha256": _sha256(assignments_path)},
            },
        },
    )
    print(
        json.dumps(
            {
                "frames": frame,
                "identities": identity_labels,
                "pending": len(pending),
                "hole_fill_rows": fill_rows,
                "detector_bridge_rows": bridge_rows,
                "excluded": list(OWNER_CONFIRMED_EXCLUSIONS),
                "observation_conservation": result.observation_conservation,
                "duplicate_right_assignments": result.duplicate_right_assignments,
                "linked_hard_motion_violations": result.linked_hard_motion_violations,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
