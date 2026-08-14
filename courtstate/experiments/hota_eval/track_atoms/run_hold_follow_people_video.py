"""Hold video that only draws moving person instances. No floor-locked boxes."""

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

from contact_identity_reacquire import IdentityMemory, reacquire_pair
from detect_track_atom_boundaries import jersey_histogram
from materialize_window_joint_ownership_video import IDENTITY_COLORS, read_video_frames


LATE1_HELD = {1: "P08", 2: "P07", 3: "P12", 4: "P10", 5: "P06", 7: "P02", 8: "P01", 9: "P05"}
LATE2_HELD = {2: "P07", 3: "P12", 4: "P10", 5: "P06", 6: "P01", 7: "P05", 9: "P08"}
LATE1_START, LATE2_START, EARLY_START, BASKET_START = 145, 210, 25, 90
HANDOFF_BASKET, HANDOFF_LATE1, HANDOFF_LATE2 = 111, 171, 241


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _mask_box(archive, start: int, frame: int, atom: int):
    key = f"f{frame - start}_a{atom}"
    if key not in archive.files:
        return None
    mask = np.asarray(archive[key], dtype=bool)
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _draw(image, box, identity: str) -> None:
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


def _desc(image, box):
    return jersey_histogram(image, {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})


def _memory_from_boxes(identity: str, frames: dict[int, np.ndarray], samples: list[tuple[int, tuple]]) -> IdentityMemory:
    descriptors, last_box, last_frame = [], None, samples[0][0]
    for frame, box in samples:
        descriptor = _desc(frames[frame], box)
        if descriptor is None:
            continue
        descriptors.append(descriptor)
        last_box, last_frame = box, frame
    if not descriptors or last_box is None:
        raise ValueError(f"no memory for {identity}")
    return IdentityMemory(identity, np.mean(np.stack(descriptors), axis=0), last_box, last_frame, last_box[3] - last_box[1])


def _load_tracklets(path: Path) -> dict[int, list[tuple[int, tuple]]]:
    by_frame: dict[int, list[tuple[int, tuple]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("cls") != "player":
            continue
        box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
        by_frame.setdefault(int(row["frame_idx"]), []).append((int(row["tracklet_id"]), box))
    return by_frame


def _person_candidates(image, sam_boxes: list[tuple], tracklets: list[tuple[int, tuple]]):
    candidates = []
    seen = []
    for box in list(sam_boxes) + [box for _, box in tracklets]:
        if any(abs(box[0] - other[0]) < 8 and abs(box[1] - other[1]) < 8 for other in seen):
            continue
        descriptor = _desc(image, box)
        if descriptor is None:
            continue
        seen.append(box)
        candidates.append((box, descriptor))
    return candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--baseline-video", required=True, type=Path)
    parser.add_argument("--early", required=True, type=Path)
    parser.add_argument("--basket", required=True, type=Path)
    parser.add_argument("--late1", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    frames = read_video_frames(args.source_video, 0, 299)
    early = np.load(args.early / "masks.npz")
    basket = np.load(args.basket / "masks.npz")
    late1 = np.load(args.late1 / "masks.npz")
    late2 = np.load(args.late2 / "masks.npz")
    tracklets = _load_tracklets(args.tracklets)
    p09_samples = []
    for frame in (100, 103, 106, 110):
        box = _mask_box(early, EARLY_START, frame, 8)
        if box:
            p09_samples.append((frame, box))
    p04_samples = []
    for frame in (160, 165, 168, 170):
        box = _mask_box(basket, BASKET_START, frame, 2)
        if box:
            p04_samples.append((frame, box))
    p09 = _memory_from_boxes("P09", frames, p09_samples)
    p04 = _memory_from_boxes("P04", frames, p04_samples)
    other = np.zeros_like(p09.descriptor)
    other[-1] = 1.0
    dummy = IdentityMemory("Pxx", other, p09.last_box, p09.last_frame, p09.height)

    baseline = cv2.VideoCapture(str(args.baseline_video))
    if not baseline.isOpened():
        raise RuntimeError("cannot open baseline")
    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-follow-people.mp4"
    h264 = args.output / "test9-window-owner-hold-follow-people-h264.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1280, 720))
    rows: list[dict] = []
    try:
        for frame_idx in range(300):
            ok, baseline_frame = baseline.read()
            if not ok:
                raise ValueError("incomplete baseline video")
            if frame_idx < HANDOFF_BASKET:
                writer.write(baseline_frame)
                continue
            image = frames[frame_idx].copy()
            if frame_idx < HANDOFF_LATE1:
                image = baseline_frame.copy()
                sam = [box for atom in range(1, 11) if (box := _mask_box(basket, BASKET_START, frame_idx, atom))]
                p09_dec, _ = reacquire_pair(
                    p09,
                    dummy,
                    _person_candidates(image, sam, tracklets.get(frame_idx, [])),
                    frame_idx=frame_idx,
                    maximum_appearance=0.48,
                    minimum_margin=0.04,
                )
                if p09_dec.bbox is not None:
                    _draw(image, p09_dec.bbox, "P09")
                    p09 = IdentityMemory("P09", p09.descriptor, p09_dec.bbox, frame_idx, p09_dec.bbox[3] - p09_dec.bbox[1])
                    rows.append({"frame_idx": frame_idx, "identity_id": "P09", "status": "followed", "bbox": [round(v, 1) for v in p09_dec.bbox]})
            elif frame_idx < HANDOFF_LATE2:
                for atom, identity in LATE1_HELD.items():
                    box = _mask_box(late1, LATE1_START, frame_idx, atom)
                    if box is None:
                        continue
                    _draw(image, box, identity)
                    rows.append({"frame_idx": frame_idx, "identity_id": identity, "status": "held", "bbox": [round(v, 1) for v in box]})
                sam = [box for atom in range(1, 10) if (box := _mask_box(late1, LATE1_START, frame_idx, atom))]
                p04_dec, _ = reacquire_pair(
                    p04,
                    dummy,
                    _person_candidates(image, sam, tracklets.get(frame_idx, [])),
                    frame_idx=frame_idx,
                    maximum_appearance=0.48,
                    minimum_margin=0.04,
                )
                if p04_dec.bbox is not None:
                    _draw(image, p04_dec.bbox, "P04")
                    p04 = IdentityMemory("P04", p04.descriptor, p04_dec.bbox, frame_idx, p04_dec.bbox[3] - p04_dec.bbox[1])
                    rows.append({"frame_idx": frame_idx, "identity_id": "P04", "status": "followed", "bbox": [round(v, 1) for v in p04_dec.bbox]})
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
    (args.output / "assignments.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "advisory_only": True,
                "test10_opened": False,
                "dashed_boxes": False,
                "static_search_boxes": False,
                "p09_followed": sum(r["identity_id"] == "P09" for r in rows),
                "p04_followed": sum(r["identity_id"] == "P04" for r in rows),
                "p05_held_late1": sum(r["identity_id"] == "P05" and r["status"] == "held" for r in rows),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"p09": sum(r["identity_id"] == "P09" for r in rows), "p04": sum(r["identity_id"] == "P04" for r in rows), "p05": sum(r["identity_id"] == "P05" for r in rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
