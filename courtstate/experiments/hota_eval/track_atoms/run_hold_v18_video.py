"""v18: faithful repo port of the v2 cutout renderer.

v2 (outputs/test9-safety-gated-anonymous-video-v2, test9-window-owner-hold-h264.mp4)
was produced by a one-off inline heredoc, recovered from the owner's exported
chat log (message 6112, 2026-08-14 14:02). This runner reproduces that script
verbatim: same window inputs (boxonly-v2 early/basket + late-anchor-boxonly-v3
late1/late2), same audit_atom_window_pipeline identity union-find, and the same
rendering contract — 28% tinted mask cutouts plus whole-mask boxes and color
banner labels.

Root cause this restores: v13+ consumed segments-v1 early/basket masks whose
atom8 bbox reaches 601x426 (whole-frame over-extension), while v2's boxonly-v2
masks stay person-sized (atom8 ~53x122). The v13-v17 "jumping #8" was an input
regression, not a rendering policy problem.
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
from anonymous_track_atom_stitcher import AtomObservation, TrackAtom

TINT_ALPHA = 0.28
BOX_THICKNESS = 4
BANNER_W = 72
BANNER_H = 30
V2_COLORS = (
    (40, 220, 255),
    (255, 120, 40),
    (80, 220, 80),
    (230, 80, 220),
    (60, 120, 255),
    (255, 210, 60),
    (180, 100, 255),
    (80, 240, 200),
    (240, 160, 80),
    (120, 180, 255),
    (180, 240, 80),
    (255, 100, 150),
)


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_window_atoms(
    directory: Path,
) -> tuple[AtomWindow, dict[str, object], np.lib.npyio.NpzFile]:
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    archive = np.load(directory / "masks.npz")
    start = int(meta["start"])
    end = int(meta["end"])
    atoms: list[TrackAtom] = []
    for seed in meta["seeds"]:
        atom_num = int(seed["anon_id"])
        rows = []
        for local in range(end - start + 1):
            key = f"f{local}_a{atom_num}"
            if key not in archive:
                continue
            full = np.asarray(archive[key], dtype=bool)
            ys, xs = np.where(full)
            if len(xs):
                rows.append(
                    AtomObservation(
                        start + local,
                        (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                        full[::4, ::4],
                    )
                )
        if rows:
            atoms.append(TrackAtom(f"{meta.get('window_id', directory.name)}-{atom_num}", tuple(rows)))
    return AtomWindow(str(meta.get("window_id", directory.name)), tuple(atoms)), meta, archive


def build_identity_labels(
    result,
) -> tuple[dict[tuple[str, str, int], str], set[tuple[str, str, int]], list[str]]:
    """Union-find over pure atoms + linked window edges, mirroring the v2 heredoc."""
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


def _encode_h264(source: Path, output: Path) -> None:
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg failed")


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
    obs_label, pending, identity_labels = build_identity_labels(result)

    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-v18.mp4"
    h264 = args.output / "test9-window-owner-hold-v18-h264.mp4"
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
        },
        "identity_engine": "audit_atom_window_pipeline union-find over linked window edges (v2 contract)",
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
        "baseline": "outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4",
        "lineage": "verbatim port of the v2 inline heredoc recovered from owner chat export msg 6112",
        "input_note": "v13-v17 jumping was caused by segments-v1 early/basket masks (atom8 601x426 over-extension); v2/v18 use boxonly-v2 masks (atom8 ~53x122)",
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
                "observation_conservation": result.observation_conservation,
                "duplicate_right_assignments": result.duplicate_right_assignments,
                "linked_hard_motion_violations": result.linked_hard_motion_violations,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
