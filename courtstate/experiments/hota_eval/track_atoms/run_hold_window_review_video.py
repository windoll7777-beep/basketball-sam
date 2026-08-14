"""Rematerialize the safety-gated hold video without minting gap IDs."""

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

from hold_window_identity_assignment import assign_held_window_identities, identity_lookup
from materialize_window_joint_ownership_video import IDENTITY_COLORS, read_video_frames


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def load_window_boxes(
    manifest: Path, masks: Path
) -> tuple[dict, dict[tuple[int, int], tuple[int, int, int, int]], tuple[str, ...]]:
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    start, end = int(meta["start"]), int(meta["end"])
    archive = np.load(masks)
    boxes: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    atom_ids: set[int] = set()
    for key in archive.files:
        local_s, atom_s = key.split("_")
        local = int(local_s[1:])
        atom = int(atom_s[1:])
        frame_idx = start + local
        if frame_idx < start or frame_idx > end:
            continue
        bbox = _mask_bbox(np.asarray(archive[key], dtype=bool))
        if bbox is None:
            continue
        boxes[(frame_idx, atom)] = bbox
        atom_ids.add(atom)
    return meta, boxes, tuple(f"{manifest.parent.name}-{atom}" for atom in sorted(atom_ids))


def load_linked_pairs(report: Path) -> tuple[tuple[str, str], ...]:
    payload = json.loads(report.read_text(encoding="utf-8"))
    pairs = []
    for block in payload["links"]:
        for row in block["pairs"]:
            pairs.append((str(row["left"]), str(row["right"])))
    return tuple(pairs)


def _color(identity_id: str) -> tuple[int, int, int]:
    if identity_id in IDENTITY_COLORS:
        return IDENTITY_COLORS[identity_id]
    palette = [
        (80, 180, 255),
        (80, 255, 160),
        (255, 160, 80),
        (180, 80, 255),
        (80, 80, 255),
        (255, 255, 80),
        (80, 255, 255),
        (255, 80, 180),
        (160, 255, 80),
        (200, 200, 200),
        (40, 200, 120),
        (200, 120, 40),
        (120, 40, 200),
    ]
    index = int(identity_id[1:]) - 1
    return palette[index % len(palette)]


def _encode_h264(source: Path, output: Path) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg h264 encode failed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--pipeline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--early", required=True, type=Path)
    parser.add_argument("--basket", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--frame-end", type=int, default=299)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    windows = {}
    boxes_by_window: dict[str, dict[tuple[int, int], tuple[int, int, int, int]]] = {}
    ranges = {}
    for name, directory in (
        ("early", args.early),
        ("basket", args.basket),
        ("late1", args.late1),
        ("late2", args.late2),
    ):
        meta, boxes, atom_ids = load_window_boxes(directory / "manifest.json", directory / "masks.npz")
        windows[name] = atom_ids
        boxes_by_window[name] = boxes
        ranges[name] = (int(meta["start"]), int(meta["end"]))

    assignment = assign_held_window_identities(
        windows,
        load_linked_pairs(args.pipeline_report),
        window_order=("early", "basket", "late1", "late2"),
        mint_new_identities_in=("early", "basket", "late1"),
    )
    lookup = identity_lookup(assignment)
    handoffs = {"early": 0, "basket": 111, "late1": 171, "late2": 241}
    active = (
        ("late2", 241, args.frame_end),
        ("late1", 171, 240),
        ("basket", 111, 170),
        ("early", 0, 110),
    )
    frames = read_video_frames(args.video, 0, args.frame_end)
    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-no-gap-mint.mp4"
    h264 = args.output / "test9-window-owner-hold-no-gap-mint-h264.mp4"
    height, width = next(iter(frames.values())).shape[:2]
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {raw}")
    overlay_rows = []
    try:
        for frame_idx in range(0, args.frame_end + 1):
            image = frames[frame_idx].copy()
            window_id = next(name for name, start, end in active if start <= frame_idx <= end)
            for atom_id, identity in lookup.items():
                if not atom_id.startswith(window_id + "-") or identity is None:
                    continue
                atom = int(atom_id.split("-", 1)[1])
                box = boxes_by_window[window_id].get((frame_idx, atom))
                if box is None:
                    continue
                color = _color(identity)
                cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, 2)
                (text_w, text_h), _ = cv2.getTextSize(identity, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(image, (box[0], max(0, box[1] - text_h - 8)), (box[0] + text_w + 6, box[1]), color, -1)
                cv2.putText(
                    image,
                    identity,
                    (box[0] + 3, max(text_h + 2, box[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
                overlay_rows.append(
                    {
                        "frame_idx": frame_idx,
                        "atom_id": atom_id,
                        "identity_id": identity,
                        "bbox": list(box),
                    }
                )
            cv2.putText(image, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
    _encode_h264(raw, h264)
    assignments_path = args.output / "assignments.jsonl"
    assignments_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in overlay_rows), encoding="utf-8")
    report = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "test10_opened": False,
        "window_policy": "earliest_active_window_holds_until_end",
        "unlinked_last_window_policy": "pending_no_new_identity",
        "handoffs": handoffs,
        "minted_identities": list(assignment.minted_identities),
        "pending_unlinked_atoms": list(assignment.pending_unlinked_atoms),
        "suppressed_new_identities": ["P14", "P15"],
        "physical_owner_review": None,
        "owner_review_status": "pending",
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
    print(json.dumps({"pending_unlinked_atoms": report["pending_unlinked_atoms"], "minted": report["minted_identities"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
