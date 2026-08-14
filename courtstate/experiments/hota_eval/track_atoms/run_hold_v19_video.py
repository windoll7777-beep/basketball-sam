"""v19: v18 cutout renderer + one owner-confirmed reconnect link.

Base is v18 (the verbatim v2 port: boxonly-v2 early/basket + late-anchor-v3
late1/late2 windows, audit_atom_window_pipeline union-find, 28% tinted cutouts,
whole-mask boxes, color banners). v19 adds exactly one manual edge:

    basket-1  <->  late2-8      (owner-confirmed 2026-08-14)

Evidence chain for the link (see session diagnosis, advisory only):
  - P03 = early-2 + basket-1 dies F170: front player (basket-9, P01) stands in
    front from F161; basket-1 mask widens 32px -> 87px (two components), and the
    pipeline records `basket-1 <-> (none) status=pending_no_assignment` at the
    basket->late1 handoff (late1 seeds at F145 landed elsewhere; late1-8 is the
    occluder, mask IoU 0.61-0.97 with basket-9 vs <=0.38 with basket-1).
  - late2-8 is the matching orphan: `late2-8 <-> (none) status=new_anonymous_or_pending`;
    first observation F210 at x[482-553] vs P03's last F170 x[512-560] (~30px),
    far-player y-profile, drifts left and exits F264 — matching the detector
    track obj17 (F188-F261, obj17@F207 [486,237,579,416]) and the light-jersey
    re-emergence visible from ~F220.
  - Gap is 39 frames (> maximum_gap_frames=15), so auto-linking correctly
    refused; this edge is owner-confirmed, not inferred.

Rendering contract is unchanged from v18/v2. The F171-209 gap stays empty on
purpose: no box is invented where no mask exists. Only the identity label of
late2-8 changes (P15 -> P03), so the same color returns with the person.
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

# Base atom ids (":r"/":s" suffixes stripped) to merge beyond the auto links.
OWNER_CONFIRMED_LINKS: tuple[tuple[str, str], ...] = (("basket-1", "late2-8"),)


def build_identity_labels_with_owner_links(
    result,
    owner_links: tuple[tuple[str, str], ...],
) -> tuple[dict[tuple[str, str, int], str], set[tuple[str, str, int]], list[str]]:
    """v18 union-find plus owner-confirmed edges between atom-id bases."""
    parent = {a.atom_id: a.atom_id for p in result.purity_results for a in p.pure_atoms}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for edge in result.window_links:
        for link in edge.links:
            if link.status == "linked":
                union(link.left_atom_id, link.right_atom_id)
    for left_base, right_base in owner_links:
        members = {
            base: [
                a.atom_id
                for p in result.purity_results
                for a in p.pure_atoms
                if a.atom_id.split(":r")[0].split(":s")[0] == base
            ]
            for base in (left_base, right_base)
        }
        for base, ids in members.items():
            if not ids:
                raise ValueError(f"owner link references unknown atom base: {base}")
        for right in members[right_base]:
            union(members[left_base][0], right)
    roots = {find(x) for x in parent}
    first = {
        root: min(
            (a.observations[0].frame_idx, a.atom_id)
            for p in result.purity_results
            for a in p.pure_atoms
            if find(a.atom_id) == root
        )
        for root in roots
    }
    labels = {
        root: f"P{i:02d}"
        for i, root in enumerate(sorted(roots, key=lambda x: first[x]), 1)
    }
    obs_label: dict[tuple[str, str, int], str] = {}
    for p in result.purity_results:
        for a in p.pure_atoms:
            base = a.atom_id.split(":r")[0].split(":s")[0]
            for row in a.observations:
                obs_label[(p.window_id, base, row.frame_idx)] = labels[find(a.atom_id)]
    pending = {
        (wid, atom_id, obs.frame_idx)
        for wid, res in result.resolutions
        for atom_id, obs in res.pending_observations
    }
    return obs_label, pending, sorted(labels.values())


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
    raw = args.output / "test9-window-owner-hold-v19.mp4"
    h264 = args.output / "test9-window-owner-hold-v19-h264.mp4"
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
    frame = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            # Earliest active window retains ownership until it ends; no premature handoff.
            candidates = [wid for wid, _ in specs if int(meta[wid]["start"]) <= frame <= int(meta[wid]["end"])]
            if candidates:
                wid = candidates[0]
                m = meta[wid]
                z = archives[wid]
                local = frame - int(m["start"])
                overlay = img.copy()
                draw = []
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
                    color = V2_COLORS[(int(label[1:]) - 1) % len(V2_COLORS)]
                    overlay[mask] = color
                    ys, xs = np.where(mask)
                    draw.append((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1), label, color))
                    overlay_rows.append(
                        {
                            "frame_idx": frame,
                            "identity_id": label,
                            "atom_id": atom,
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
        "window_policy": "earliest_active_window_holds_until_end",
        "rendering_contract": {
            "cutout": "mask pixels tinted with identity color at alpha 0.28 (v2 contract)",
            "box": "whole-mask bbox rectangle thickness 4",
            "label": "color banner 72x30 above box, black text",
            "pending_observations": "skipped (not drawn)",
            "gap_frames": "no box drawn where no mask exists (P03 F171-209 stays empty by design)",
        },
        "identity_engine": "audit_atom_window_pipeline union-find + owner_confirmed_links (v19)",
        "owner_confirmed_links": [
            {
                "left": "basket-1",
                "right": "late2-8",
                "confirmed_by": "owner 2026-08-14 (session diagnosis)",
                "auto_status_before": {
                    "basket_to_late1": "basket-1 <-> none (pending_no_assignment)",
                    "late1_to_late2": "late2-8 <-> none (new_anonymous_or_pending)",
                },
                "evidence": {
                    "position_gap_px": 30,
                    "p03_last_bbox_f170": [512, 309, 560, 455],
                    "late2_8_first_bbox_f210": [482, 236, 553, 392],
                    "gap_frames": 39,
                    "detector_bridge": "obj17 F188-F261 (obj17@F207 [486,237,579,416])",
                    "occlusion": "front player basket-9 (P01) masks widen basket-1 32->87px during F161-166",
                },
            }
        ],
        "identities": identity_labels,
        "pending_observation_count": len(pending),
        "observation_conservation": result.observation_conservation,
        "duplicate_right_assignments": result.duplicate_right_assignments,
        "linked_hard_motion_violations": result.linked_hard_motion_violations,
        "frames": frame,
        "handoffs": {
            "early_to_basket": 111,
            "basket_to_late1": 171,
            "late1_to_late2": 241,
        },
        "baseline": "outputs/test9-safety-gated-anonymous-video-v18 (bit-identical v2 port)",
        "lineage": "v18 + single owner-confirmed link basket-1<->late2-8",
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
                "observation_conservation": result.observation_conservation,
                "duplicate_right_assignments": result.duplicate_right_assignments,
                "linked_hard_motion_violations": result.linked_hard_motion_violations,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
