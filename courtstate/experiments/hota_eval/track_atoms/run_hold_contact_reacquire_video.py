"""Redraw the hold contact window by reacquiring P01/P03 with appearance and motion."""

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

from contact_identity_reacquire import (
    IdentityMemory,
    predict_box,
    reacquire_pair,
    search_appearance_boxes,
)
from detect_track_atom_boundaries import jersey_histogram
from materialize_window_joint_ownership_video import IDENTITY_COLORS, read_video_frames


LATE1_OTHERS = {1: "P08", 2: "P07", 3: "P12", 4: "P10", 5: "P06", 7: "P02"}
LATE2_HELD = {2: "P07", 3: "P12", 4: "P10", 5: "P06", 6: "P01", 7: "P05", 9: "P08"}
LATE1_START, LATE2_START = 145, 210
HANDOFF_LATE1, HANDOFF_LATE2 = 171, 241
SEPARATE_FRAMES = (140, 145, 148, 150)


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _mask_box(archive, start: int, frame: int, atom: int) -> tuple[float, float, float, float] | None:
    key = f"f{frame - start}_a{atom}"
    if key not in archive.files:
        return None
    mask = np.asarray(archive[key], dtype=bool)
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _draw(image: np.ndarray, box: tuple[float, float, float, float], identity: str) -> None:
    color = IDENTITY_COLORS.get(identity, (0, 255, 0))
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    (text_w, text_h), _ = cv2.getTextSize(identity, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(image, (x1, max(0, y1 - text_h - 8)), (x1 + text_w + 6, y1), color, -1)
    cv2.putText(image, identity, (x1 + 3, max(text_h + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


def _encode_h264(source: Path, output: Path) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg h264 encode failed")


def _memory(frames: dict[int, np.ndarray], archive, identity: str, atom: int) -> IdentityMemory:
    descriptors = []
    last_box = None
    for frame in SEPARATE_FRAMES:
        box = _mask_box(archive, 90, frame, atom)
        if box is None:
            continue
        descriptor = jersey_histogram(
            frames[frame], {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}
        )
        if descriptor is None:
            continue
        descriptors.append(descriptor)
        last_box = box
    if not descriptors or last_box is None:
        raise ValueError(f"no separate appearance memory for {identity}")
    stacked = np.mean(np.stack(descriptors), axis=0)
    return IdentityMemory(identity, stacked, last_box, SEPARATE_FRAMES[-1], last_box[3] - last_box[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--baseline-video", required=True, type=Path)
    parser.add_argument("--basket", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    frames = read_video_frames(args.source_video, 0, 299)
    basket = np.load(args.basket / "masks.npz")
    late1 = np.load(args.late1 / "masks.npz")
    late2 = np.load(args.late2 / "masks.npz")
    p03 = _memory(frames, basket, "P03", 1)
    p01 = _memory(frames, basket, "P01", 9)
    baseline = cv2.VideoCapture(str(args.baseline_video))
    if not baseline.isOpened():
        raise RuntimeError("cannot open baseline hold video")
    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-contact-reacquire.mp4"
    h264 = args.output / "test9-window-owner-hold-contact-reacquire-h264.mp4"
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
            image = frames[frame_idx].copy()
            if frame_idx < HANDOFF_LATE2:
                for atom, identity in LATE1_OTHERS.items():
                    box = _mask_box(late1, LATE1_START, frame_idx, atom)
                    if box is None:
                        continue
                    _draw(image, box, identity)
                    rows.append({"frame_idx": frame_idx, "identity_id": identity, "status": "held", "bbox": [round(v, 1) for v in box]})
                p01_box = _mask_box(late1, LATE1_START, frame_idx, 8)
                candidates = []
                if p01_box is not None:
                    descriptor = jersey_histogram(
                        image, {"x1": p01_box[0], "y1": p01_box[1], "x2": p01_box[2], "y2": p01_box[3]}
                    )
                    candidates.append((p01_box, descriptor))
                predicted = predict_box(p03, frame_idx, (2.0, 0.0) if p03.last_frame <= 150 else (0.0, 0.0))
                candidates.extend(search_appearance_boxes(image, p03, predicted))
                got03, got01 = reacquire_pair(p03, p01, candidates, frame_idx=frame_idx)
                for decision in (got03, got01):
                    if decision.bbox is None:
                        rows.append(
                            {
                                "frame_idx": frame_idx,
                                "identity_id": decision.identity_id,
                                "status": decision.status,
                                "bbox": None,
                                "appearance": decision.appearance,
                                "margin": decision.margin,
                            }
                        )
                        continue
                    _draw(image, decision.bbox, decision.identity_id)
                    rows.append(
                        {
                            "frame_idx": frame_idx,
                            "identity_id": decision.identity_id,
                            "status": decision.status,
                            "bbox": [round(v, 1) for v in decision.bbox],
                            "appearance": decision.appearance,
                            "margin": decision.margin,
                        }
                    )
                    if decision.identity_id == "P03":
                        p03 = IdentityMemory("P03", p03.descriptor, decision.bbox, frame_idx, decision.bbox[3] - decision.bbox[1])
                    else:
                        p01 = IdentityMemory("P01", p01.descriptor, decision.bbox, frame_idx, decision.bbox[3] - decision.bbox[1])
            else:
                for atom, identity in LATE2_HELD.items():
                    box = _mask_box(late2, LATE2_START, frame_idx, atom)
                    if box is None:
                        continue
                    _draw(image, box, identity)
                    rows.append({"frame_idx": frame_idx, "identity_id": identity, "status": "held", "bbox": [round(v, 1) for v in box]})
            cv2.putText(image, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
        baseline.release()
    _encode_h264(raw, h264)
    (args.output / "assignments.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    recovered = [row for row in rows if row["identity_id"] == "P03" and row["bbox"] is not None]
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "advisory_only": True,
                "test10_opened": False,
                "identity_assignment_allowed": False,
                "policy": "contact_reacquire_appearance_motion_shape",
                "dashed_boxes": False,
                "p03_reacquired_frames": len(recovered),
                "owner_review_status": "pending",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"p03_reacquired_frames": len(recovered)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
