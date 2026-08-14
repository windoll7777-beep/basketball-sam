"""v20: v19 + two more owner-confirmed reconnects + per-identity hole filling.

Changes over v19 (which was v18/v2 + basket-1<->late2-8):

1. Owner-confirmed links (three total):
     basket-1  <->  late2-8   (P03, confirmed 2026-08-14, evidence in v19 report)
     basket-2  <->  late2-1   (P04: basket-2 sweeps right x338->768 F111-170 and
                               stops tracking at the window end; late2-1 sweeps
                               back left from F210 x[633-698]; detector obj21
                               peaks right at x~737-769 around F191-203 between
                               them; owner watched the person become "P14")
     early-8   <->  late1-3   (far player: early-8 drifts left to x[628-673] by
                               F110; late1-3 sweeps left F145-234; detector obj24
                               [625-688]@F110 matches early-8 and is frame-aligned
                               with late1-3 through F210; the basket window never
                               seeded him - basket-8 is a different far player
                               standing at x[879-937])

2. Overlap policy: "earliest active window holds" becomes per-identity. The
   earliest active window that HAS the identity still owns it (no premature
   handoff, no double draw), but when the owning window has no observation for
   an identity on a frame, a later window's atom of that identity may fill the
   hole. This recovers frames where SAM masks exist but v2/v19 suppressed them:
     P03 late2-8 F210-240, P04 late2-1 F210-240, far player late1-3 F145-170
     and F210-234-side fills, P11 basket-8 F90-110, P13 late1-6 F145-170.

Remaining gaps are true data holes (no SAM mask anywhere): P03/P04 F171-209,
far player F111-144. Filling those needs the detector-track bridge layer
(tracks.jsonl obj24/obj21-style motion interpolation), which is out of scope
for this renderer; no box is invented where no mask exists.

Label note: identities renumber by birth order after merges (12 remain), so
the former P13 (late1-6) becomes P12 and its palette color changes. Merged
identities keep the older label: P09 absorbs P12, P04 absorbs P14.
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
        if window.window_id != wid:
            raise ValueError(f"window id mismatch for {directory}: {window.window_id}")
        windows.append(window)
        meta[wid] = m
        archives[wid] = z

    result = audit_atom_window_pipeline(windows)
    obs_label, pending, identity_labels = build_identity_labels_with_owner_links(result, OWNER_CONFIRMED_LINKS)

    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-v20.mp4"
    h264 = args.output / "test9-window-owner-hold-v20-h264.mp4"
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
        "window_policy": "per_identity_earliest_window_owns_with_hole_fill",
        "rendering_contract": {
            "cutout": "mask pixels tinted with identity color at alpha 0.28 (v2 contract)",
            "box": "whole-mask bbox rectangle thickness 4",
            "label": "color banner 72x30 above box, black text",
            "pending_observations": "skipped (not drawn)",
            "hole_fill": "later-window atoms may draw when no earlier active window drew that identity on the frame",
            "gap_frames": "no box drawn where no mask exists (P03/P04 F171-209, far player F111-144 stay empty by design)",
        },
        "identity_engine": "audit_atom_window_pipeline union-find + owner_confirmed_links (v20)",
        "owner_confirmed_links": [
            {
                "left": "basket-1",
                "right": "late2-8",
                "identity": "P03",
                "confirmed_by": "owner 2026-08-14 (session diagnosis)",
                "evidence": {
                    "position_gap_px": 30,
                    "gap_frames": 39,
                    "detector_bridge": "obj17 F188-F261",
                    "occlusion": "front player basket-9 (P01) widens basket-1 mask 32->87px F161-166",
                },
            },
            {
                "left": "basket-2",
                "right": "late2-1",
                "identity": "P04",
                "confirmed_by": "owner 2026-08-14 (watched the person become P14)",
                "evidence": {
                    "trajectory": "basket-2 sweeps right x338->768 F111-170 (continuing early-3 x335); late2-1 sweeps left from x[633-698] F210",
                    "detector_bridge": "obj21 peaks right x737-769 around F191-203 between the two SAM spans; obj21@F209 [634-724] ~ late2-1@F210 [633-698]",
                    "gap_frames": 39,
                },
            },
            {
                "left": "early-8",
                "right": "late1-3",
                "identity": "P09 (absorbs P12)",
                "confirmed_by": "owner 2026-08-14 ('no occlusion, label switched 9 -> 12')",
                "evidence": {
                    "trajectory": "early-8 drifts left to x[628-673] by F110; late1-3 sweeps left F145-234 and exits F234",
                    "detector_bridge": "obj24@F110 [625-688] matches early-8@F110 [628-673]; obj24 is frame-aligned with late1-3 F145-F210",
                    "note": "basket window never seeded this player; basket-8 is a different far player standing at x[879-937]",
                    "gap_frames": 34,
                },
            },
        ],
        "identities": identity_labels,
        "pending_observation_count": len(pending),
        "observation_conservation": result.observation_conservation,
        "duplicate_right_assignments": result.duplicate_right_assignments,
        "linked_hard_motion_violations": result.linked_hard_motion_violations,
        "frames": frame,
        "hole_fill_rows": fill_rows,
        "handoffs": {
            "early_to_basket": 111,
            "basket_to_late1": 171,
            "late1_to_late2": 241,
        },
        "baseline": "outputs/test9-safety-gated-anonymous-video-v19",
        "lineage": "v19 + links (basket-2<->late2-1, early-8<->late1-3) + per-identity hole fill",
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
                "owner_confirmed_links": list(OWNER_CONFIRMED_LINKS),
                "hole_fill_rows": fill_rows,
                "observation_conservation": result.observation_conservation,
                "duplicate_right_assignments": result.duplicate_right_assignments,
                "linked_hard_motion_violations": result.linked_hard_motion_violations,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
