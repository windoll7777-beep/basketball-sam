"""Hold video: stop merged P01 boxes and keep unmatched P03 pending/recoverable."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from hold_merge_policy import BBox, BoxDecision, decide_held_box, decide_unlinked_identity
from materialize_window_joint_ownership_video import IDENTITY_COLORS, read_video_frames


LATE1_HELD = {1: "P08", 2: "P07", 3: "P12", 4: "P10", 5: "P06", 7: "P02", 8: "P01", 9: "P05"}
LATE2_HELD = {2: "P07", 3: "P12", 4: "P10", 5: "P06", 6: "P01", 7: "P05", 9: "P08"}
P03_LAST_BOX: BBox = (513.0, 278.0, 561.0, 454.0)
LATE1_START, LATE2_START = 145, 210
HANDOFF_LATE1, HANDOFF_LATE2 = 171, 241


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _bbox(mask: np.ndarray) -> BBox | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _load_boxes(masks: Path, start: int) -> dict[tuple[int, int], BBox]:
    archive = np.load(masks)
    boxes: dict[tuple[int, int], BBox] = {}
    for key in archive.files:
        local_s, atom_s = key.split("_")
        box = _bbox(np.asarray(archive[key], dtype=bool))
        if box is None:
            continue
        boxes[(start + int(local_s[1:]), int(atom_s[1:]))] = box
    return boxes


def _load_tracklets(path: Path) -> dict[int, tuple[tuple[int, BBox], ...]]:
    by_frame: dict[int, list[tuple[int, BBox]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("cls") != "player":
            continue
        frame = int(row["frame_idx"])
        box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
        by_frame.setdefault(frame, []).append((int(row["tracklet_id"]), box))
    return {frame: tuple(rows) for frame, rows in by_frame.items()}


def _draw(image: np.ndarray, box: BBox, identity: str, dashed: bool = False) -> None:
    color = IDENTITY_COLORS.get(identity, (0, 255, 0))
    x1, y1, x2, y2 = (int(v) for v in box)
    if dashed:
        for x in range(x1, x2, 8):
            cv2.line(image, (x, y1), (min(x + 4, x2), y1), color, 2)
            cv2.line(image, (x, y2), (min(x + 4, x2), y2), color, 2)
        for y in range(y1, y2, 8):
            cv2.line(image, (x1, y), (x1, min(y + 4, y2)), color, 2)
            cv2.line(image, (x2, y), (x2, min(y + 4, y2)), color, 2)
    else:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    label = identity if not dashed else f"{identity}?"
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(image, (x1, max(0, y1 - text_h - 8)), (x1 + text_w + 6, y1), color, -1)
    cv2.putText(image, label, (x1 + 3, max(text_h + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


def _encode_h264(source: Path, output: Path) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg h264 encode failed")


def _frame_decisions(
    frame_idx: int,
    held: dict[int, str],
    boxes: dict[tuple[int, int], BBox],
    references: dict[int, BBox],
    tracklets: tuple[tuple[int, BBox], ...],
    recover_p03: bool,
) -> list[BoxDecision]:
    decisions: list[BoxDecision] = []
    extras: list[BBox] = []
    claimed: set[int] = set()
    for atom, identity in held.items():
        current = boxes.get((frame_idx, atom))
        reference = references.get(atom)
        decision = decide_held_box(identity, current, reference, tracklets=tracklets)
        if decision.status == "split_keep" and current is not None and reference is not None:
            from hold_merge_policy import split_inflated_box

            _, extra = split_inflated_box(reference, current)
            if extra is not None:
                extras.append(extra)
        if decision.bbox is not None:
            for tracklet_id, box in tracklets:
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                if decision.bbox[0] <= cx <= decision.bbox[2] and decision.bbox[1] <= cy <= decision.bbox[3]:
                    claimed.add(tracklet_id)
        decisions.append(decision)
    if recover_p03:
        extra = extras[0] if extras else None
        decisions.append(decide_unlinked_identity("P03", P03_LAST_BOX, extra, tracklets, claimed))
    return decisions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--baseline-video", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    late1_boxes = _load_boxes(args.late1 / "masks.npz", LATE1_START)
    late2_boxes = _load_boxes(args.late2 / "masks.npz", LATE2_START)
    tracklets = _load_tracklets(args.tracklets)
    late1_ref = {atom: late1_boxes[(HANDOFF_LATE1, atom)] for atom in LATE1_HELD if (HANDOFF_LATE1, atom) in late1_boxes}
    late2_ref = {atom: late2_boxes[(HANDOFF_LATE2, atom)] for atom in LATE2_HELD if (HANDOFF_LATE2, atom) in late2_boxes}
    source = read_video_frames(args.source_video, 0, 299)
    baseline = cv2.VideoCapture(str(args.baseline_video))
    if not baseline.isOpened():
        raise RuntimeError("cannot open baseline hold video")
    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-merge-pending.mp4"
    h264 = args.output / "test9-window-owner-hold-merge-pending-h264.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {raw}")
    rows: list[dict] = []
    try:
        for frame_idx in range(300):
            ok, baseline_frame = baseline.read()
            if not ok:
                raise ValueError("incomplete baseline video")
            if frame_idx < HANDOFF_LATE1:
                writer.write(baseline_frame)
                continue
            image = source[frame_idx].copy()
            if frame_idx < HANDOFF_LATE2:
                decisions = _frame_decisions(
                    frame_idx, LATE1_HELD, late1_boxes, late1_ref, tracklets.get(frame_idx, ()), True
                )
            else:
                decisions = _frame_decisions(
                    frame_idx, LATE2_HELD, late2_boxes, late2_ref, tracklets.get(frame_idx, ()), True
                )
            for decision in decisions:
                if decision.bbox is None:
                    rows.append(
                        {
                            "frame_idx": frame_idx,
                            "identity_id": decision.identity_id,
                            "status": decision.status,
                            "reason": decision.reason,
                            "bbox": None,
                        }
                    )
                    continue
                dashed = decision.status.startswith("pending")
                _draw(image, decision.bbox, decision.identity_id, dashed=dashed)
                rows.append(
                    {
                        "frame_idx": frame_idx,
                        "identity_id": decision.identity_id,
                        "status": decision.status,
                        "reason": decision.reason,
                        "bbox": [round(v, 1) for v in decision.bbox],
                    }
                )
            cv2.putText(image, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
        baseline.release()
    _encode_h264(raw, h264)
    (args.output / "assignments.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "advisory_only": True,
                "test10_opened": False,
                "identity_assignment_allowed": False,
                "policy": "merge_split_and_unlinked_pending",
                "handoffs": {"late1": HANDOFF_LATE1, "late2": HANDOFF_LATE2},
                "unlinked_recovered": ["P03"],
                "suppressed_new_ids": ["P14", "P15"],
                "owner_review_status": "pending",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "p03_drawn": sum(r["identity_id"] == "P03" and r["bbox"] is not None for r in rows),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
