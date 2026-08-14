"""v22: fully automatic stitch pipeline — no per-case human constants.

Replaces every v21 hardcode with a derived decision:

  OWNER_CONFIRMED_EXCLUSIONS -> mask-level static test (auto_gap_link_scorer):
      an atom with >=40 observations whose mask never moves 60px is not a
      player (finds the basket-8 ad board at 37.9px on the manual windows).
  OWNER_CONFIRMED_LINKS     -> score_link_candidates auto_accept verdicts,
      consumed greedily best-first with each atom used at most once.
  DETECTOR_BRIDGES          -> for every bridge-verified accepted link, the
      scoring track's own live frames intersected with the link's gap
      interval (obj17 x F188-209 for P03, obj24 x F111-144 for P09).

Review-verdict pairs are never merged: they land in a review queue payload,
preserving the "no force-merge for coverage" rule. Rendering contract is the
v21 renderer verbatim (per-identity earliest-window ownership + hole fill +
mask-free detector bridges). Works on any window set: point --early/--basket/
--late1/--late2 at the auto-seeded windows for the end-to-end run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from anonymous_atom_window_pipeline import AtomWindow, audit_atom_window_pipeline
from auto_gap_link_scorer import (
    BRIDGE_MAX_TRACK_DISTANCE_PX,
    STATIC_DISPLACEMENT_PX,
    STATIC_MIN_OBS,
    atom_centers_and_heights,
    displacement,
    score_link_candidates,
    track_max_hop,
)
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
from run_hold_v21_video import load_detector_tracks


def derive_non_players(atoms: dict[str, list[tuple[int, tuple[float, float], float]]]) -> tuple[set[str], list[dict]]:
    rows = []
    for atom_id, obs in sorted(atoms.items()):
        moved = displacement([c for _, c, _ in obs])
        if len(obs) >= STATIC_MIN_OBS and moved < STATIC_DISPLACEMENT_PX:
            rows.append({"atom": atom_id, "observations": len(obs), "displacement_px": round(moved, 1)})
    return {row["atom"] for row in rows}, rows


# Same-window atom pairs whose masks overlap at mean IoU > DUP_MEAN_IOU on at
# least DUP_MIN_CO_FRAMES co-present frames are one person seeded twice; the
# shorter atom (fewer observations, then higher atom id) is a phantom identity.
# Calibration: test11 true duplicates w3(4,7)=0.92, w4(5,8,14)~0.98; test9
# late2(8,9) guarding crossing peaks 0.97 for 10 frames but means 0.09 overall,
# and every other pair on either video stays below 0.6.
DUP_MEAN_IOU = 0.6
DUP_MIN_CO_FRAMES = 10


def derive_window_duplicates(
    raw_windows: list[AtomWindow],
    archives: dict[str, np.lib.npyio.NpzFile],
    meta: dict[str, dict[str, object]],
) -> tuple[set[str], list[dict]]:
    dropped: set[str] = set()
    rows: list[dict] = []
    for window in raw_windows:
        wid = window.window_id
        z = archives[wid]
        start = int(meta[wid]["start"])
        n = int(meta[wid]["end"]) - start + 1
        ordered = sorted(window.atoms, key=lambda a: (-len(a.observations), a.atom_id))
        for i, keep in enumerate(ordered):
            if keep.atom_id in dropped:
                continue
            ka = int(keep.atom_id.split(":r")[0].split(":s")[0].split("-")[1])
            for dup in ordered[i + 1:]:
                if dup.atom_id in dropped:
                    continue
                kb = int(dup.atom_id.split(":r")[0].split(":s")[0].split("-")[1])
                ious = []
                for local in range(n):
                    x, y = f"f{local}_a{ka}", f"f{local}_a{kb}"
                    if x not in z or y not in z:
                        continue
                    ma = np.asarray(z[x], dtype=bool)
                    mb = np.asarray(z[y], dtype=bool)
                    union = int((ma | mb).sum())
                    if union:
                        ious.append(int((ma & mb).sum()) / union)
                if len(ious) >= DUP_MIN_CO_FRAMES and sum(ious) / len(ious) > DUP_MEAN_IOU:
                    dropped.add(dup.atom_id)
                    rows.append(
                        {
                            "atom": dup.atom_id,
                            "duplicate_of": keep.atom_id,
                            "window": wid,
                            "co_frames": len(ious),
                            "mean_mask_iou": round(sum(ious) / len(ious), 3),
                        }
                    )
    return dropped, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--early", type=Path, default=Path("outputs/test9-same-anchor-boxonly-v2/early"))
    parser.add_argument("--basket", type=Path, default=Path("outputs/test9-same-anchor-boxonly-v2/basket"))
    parser.add_argument("--late1", type=Path, default=Path("outputs/test9-late-anchor-boxonly-v3/late1"))
    parser.add_argument("--late2", type=Path, default=Path("outputs/test9-late-anchor-boxonly-v3/late2"))
    parser.add_argument("--tracks", type=Path, default=Path("outputs/test9-anchor-safe-v1/tracks.jsonl"))
    parser.add_argument(
        "--windows-root",
        type=Path,
        default=None,
        help="directory of window subdirs (manifest.json + masks.npz) ordered by start frame; overrides the four named window args",
    )
    parser.add_argument("--baseline", default="outputs/test9-safety-gated-anonymous-video-v21")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    if args.windows_root is not None:
        entries = []
        for directory in sorted(args.windows_root.iterdir()):
            manifest = directory / "manifest.json"
            if manifest.is_file():
                entries.append((int(json.loads(manifest.read_text(encoding="utf-8"))["start"]), directory.name, directory))
        specs = tuple((name, directory) for _, name, directory in sorted(entries))
    else:
        specs = (
            ("early", args.early),
            ("basket", args.basket),
            ("late1", args.late1),
            ("late2", args.late2),
        )
    raw_windows: list[AtomWindow] = []
    meta: dict[str, dict[str, object]] = {}
    archives: dict[str, np.lib.npyio.NpzFile] = {}
    for wid, directory in specs:
        window, m, z = load_window_atoms(directory)
        if window.window_id != wid:
            raise ValueError(f"window id mismatch for {directory}: {window.window_id}")
        raw_windows.append(window)
        meta[wid] = m
        archives[wid] = z

    atoms: dict[str, list[tuple[int, tuple[float, float], float]]] = {}
    for wid, m in meta.items():
        for seed in m["seeds"]:
            atoms[f"{wid}-{int(seed['anon_id'])}"] = atom_centers_and_heights(archives, meta, wid, int(seed["anon_id"]))
    non_players, non_player_rows = derive_non_players(atoms)
    duplicates, duplicate_rows = derive_window_duplicates(raw_windows, archives, meta)

    windows: list[AtomWindow] = []
    for window in raw_windows:
        kept = tuple(
            a
            for a in window.atoms
            if a.atom_id.split(":r")[0].split(":s")[0] not in non_players
            and a.atom_id.split(":r")[0].split(":s")[0] not in duplicates
        )
        windows.append(AtomWindow(window.window_id, kept))

    result = audit_atom_window_pipeline(windows)
    linked_right, linked_left = set(), set()
    for edge in result.window_links:
        for link in edge.links:
            if link.status == "linked":
                if link.left_atom_id:
                    linked_left.add(link.left_atom_id.split(":r")[0].split(":s")[0])
                if link.right_atom_id:
                    linked_right.add(link.right_atom_id.split(":r")[0].split(":s")[0])
    tracks = load_detector_tracks(args.tracks)
    candidates = score_link_candidates(atoms, tracks, linked_left, linked_right, non_players | duplicates)

    auto_links: list[tuple[str, str]] = []
    auto_link_rows: list[dict] = []
    used: set[str] = set()
    for row in candidates:
        if row["verdict"] != "auto_accept":
            continue
        if row["left"] in used or row["right"] in used:
            continue
        used.update((row["left"], row["right"]))
        auto_links.append((row["left"], row["right"]))
        auto_link_rows.append({k: row[k] for k in ("left", "right", "gap_frames", "endpoint_px", "bridge", "bridge_max_side_px", "reason")})
    review_queue = [
        {k: row[k] for k in ("left", "right", "gap_frames", "endpoint_px", "bridge", "bridge_max_side_px", "reason")}
        for row in candidates
        if row["verdict"] == "review"
    ]

    # Detector bridges derive from bridge-verified links: the scoring track's
    # live span intersected with the link's gap interval. The track must also
    # be internally smooth over that interval — a ByteTrack id that hops
    # between people can match both endpoints while its middle is garbage
    # (test11 obj7: endpoints 2px apart, 325px internal hops).
    detector_bridges: list[tuple[str, int, int, int]] = []
    for row in auto_link_rows:
        if row["bridge"] is None or (row["bridge_max_side_px"] or math.inf) > BRIDGE_MAX_TRACK_DISTANCE_PX:
            continue
        obj_id = int(row["bridge"][3:])
        track = tracks.get(obj_id, {})
        if not track:
            continue
        left_last = atoms[row["left"]][-1][0]
        right_first = atoms[row["right"]][0][0]
        f0 = max(left_last + 1, min(track))
        f1 = min(right_first - 1, max(track))
        if f0 > f1:
            continue
        if track_max_hop(track, f0, f1) > BRIDGE_MAX_TRACK_DISTANCE_PX:
            continue
        detector_bridges.append((row["left"], obj_id, f0, f1))

    obs_label, pending, identity_labels = build_identity_labels_with_owner_links(result, tuple(auto_links))
    rep_label: dict[str, str] = {}
    for (wid, atom, _frame), label in obs_label.items():
        rep_label.setdefault(atom.split(":r")[0].split(":s")[0], label)
    detector_tracks = tracks

    args.output.mkdir(parents=True)
    tag = args.output.name
    raw = args.output / f"{tag}.mp4"
    h264 = args.output / f"{tag}-h264.mp4"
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
                        if atom in non_players or atom in duplicates:
                            continue
                        key = f"f{local}_a{atom_num}"
                        if key not in z or (wid, atom, frame) in pending:
                            continue
                        label = obs_label.get((wid, atom, frame))
                        mask = np.asarray(z[key], dtype=bool)
                        if label is None or not mask.any():
                            continue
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
                for rep_base, obj_id, f0, f1 in detector_bridges:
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
    ordered = [wid for wid, _ in specs]
    handoffs = {f"{ordered[i]}_to_{ordered[i + 1]}": int(meta[ordered[i]]["end"]) + 1 for i in range(len(ordered) - 1)}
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
        },
        "identity_engine": "audit_atom_window_pipeline union-find + scorer auto_accept links (zero human constants)",
        "auto_exclusions": non_player_rows,
        "auto_dedup": duplicate_rows,
        "auto_links": auto_link_rows,
        "derived_detector_bridges": [
            {"identity_rep": rep, "obj_id": obj, "frames": [f0, f1]} for rep, obj, f0, f1 in detector_bridges
        ],
        "review_queue_not_merged": review_queue,
        "identities": identity_labels,
        "pending_observation_count": len(pending),
        "observation_conservation": result.observation_conservation,
        "duplicate_right_assignments": result.duplicate_right_assignments,
        "linked_hard_motion_violations": result.linked_hard_motion_violations,
        "frames": frame,
        "hole_fill_rows": fill_rows,
        "detector_bridge_rows": bridge_rows,
        "handoffs": handoffs,
        "baseline": args.baseline,
        "lineage": "v21 renderer with scorer-derived exclusions/links/bridges; no owner facts enter inference logic",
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
                "auto_exclusions": sorted(non_players),
                "auto_dedup": sorted(duplicates),
                "auto_links": auto_links,
                "review_queue": [(r["left"], r["right"]) for r in review_queue],
                "observation_conservation": result.observation_conservation,
                "duplicate_right_assignments": result.duplicate_right_assignments,
                "linked_hard_motion_violations": result.linked_hard_motion_violations,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
