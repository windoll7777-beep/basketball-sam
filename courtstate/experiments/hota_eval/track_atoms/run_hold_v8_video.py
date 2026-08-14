"""v8 hold video: drop P11, keep P09 (do not mint P12), follow people only."""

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


# late1-3 is the same white player as P09, not a new P12.
LATE1_HELD = {1: "P08", 2: "P07", 3: "P09", 4: "P10", 5: "P06", 7: "P02", 8: "P01", 9: "P05"}
LATE2_HELD = {2: "P07", 3: "P09", 4: "P10", 5: "P06", 6: "P01", 7: "P05", 9: "P08"}
EARLY_START, BASKET_START, LATE1_START, LATE2_START = 25, 90, 145, 210
HANDOFF_BASKET, HANDOFF_LATE1, HANDOFF_LATE2 = 111, 171, 241
MAX_PERSON_AREA = 22000
MAX_PERSON_HEIGHT = 250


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


def _reasonable(box) -> bool:
    if box is None:
        return False
    width, height = box[2] - box[0], box[3] - box[1]
    return 20 <= width <= 160 and 80 <= height <= MAX_PERSON_HEIGHT and width * height <= MAX_PERSON_AREA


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
        raise RuntimeError(completed.stderr.strip() or "ffmpeg failed")


def _desc(image, box):
    return jersey_histogram(image, {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})


def _memory(identity: str, frames, samples) -> IdentityMemory:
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
        if not _reasonable(box):
            continue
        by_frame.setdefault(int(row["frame_idx"]), []).append((int(row["tracklet_id"]), box))
    return by_frame


def _erase_box(dest, src, box) -> None:
    if box is None:
        return
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    x2, y2 = min(src.shape[1], x2), min(src.shape[0], y2)
    if x2 > x1 and y2 > y1:
        dest[y1:y2, x1:x2] = src[y1:y2, x1:x2]


def main(argv=None) -> int:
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

    p09_samples = [(f, b) for f in (100, 103, 106, 110) if (b := _mask_box(early, EARLY_START, f, 8))]
    p03_samples = [(f, b) for f in (140, 145, 148, 150) if (b := _mask_box(early if f < 90 else basket, EARLY_START if f < 90 else BASKET_START, f, 1 if f >= 90 else 3))]
    # P03 in basket window is atom 1; before 90 use early-3 if needed. Prefer basket 140-150.
    p03_samples = [(f, b) for f in (140, 145, 148, 150) if (b := _mask_box(basket, BASKET_START, f, 1))]
    p04_samples = [(f, b) for f in (100, 104, 108, 110) if (b := _mask_box(early, EARLY_START, f, 2))]
    p09 = _memory("P09", frames, p09_samples)
    p03 = _memory("P03", frames, p03_samples)
    p04 = _memory("P04", frames, p04_samples)
    other = np.zeros_like(p09.descriptor)
    other[-1] = 1.0
    dummy = IdentityMemory("Pxx", other, p09.last_box, p09.last_frame, p09.height)

    baseline = cv2.VideoCapture(str(args.baseline_video))
    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-v8.mp4"
    h264 = args.output / "test9-window-owner-hold-v8-h264.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1280, 720))
    rows = []
    locked_p09 = None
    try:
        for frame_idx in range(300):
            ok, base = baseline.read()
            if not ok:
                raise ValueError("incomplete baseline")
            if frame_idx < HANDOFF_BASKET:
                writer.write(base)
                continue
            source = frames[frame_idx]
            if frame_idx < HANDOFF_LATE1:
                image = base.copy()
                _erase_box(image, source, _mask_box(basket, BASKET_START, frame_idx, 8))
                p09_box = None
                if frame_idx >= 145:
                    cand = _mask_box(late1, LATE1_START, frame_idx, 3)
                    if _reasonable(cand):
                        p09_box = cand
                if p09_box is None and locked_p09 is not None:
                    for tid, box in tracklets.get(frame_idx, []):
                        if tid == locked_p09 and _reasonable(box):
                            p09_box = box
                            break
                if p09_box is None:
                    people = [box for _, box in tracklets.get(frame_idx, []) if _reasonable(box)]
                    sam = [b for a in range(1, 11) if a != 8 and _reasonable(b := _mask_box(basket, BASKET_START, frame_idx, a))]
                    candidates = [(b, _desc(source, b)) for b in people + sam if _desc(source, b) is not None]
                    dec, _ = reacquire_pair(p09, dummy, candidates, frame_idx=frame_idx, maximum_appearance=0.45, minimum_margin=0.05)
                    if dec.bbox is not None and _reasonable(dec.bbox):
                        p09_box = dec.bbox
                if p09_box is not None:
                    _draw(image, p09_box, "P09")
                    p09 = IdentityMemory("P09", p09.descriptor, p09_box, frame_idx, p09_box[3] - p09_box[1])
                    for tid, box in tracklets.get(frame_idx, []):
                        if abs(box[0] - p09_box[0]) < 12 and abs(box[1] - p09_box[1]) < 12:
                            locked_p09 = tid
                    rows.append({"frame_idx": frame_idx, "identity_id": "P09", "bbox": [round(v, 1) for v in p09_box]})
            elif frame_idx < HANDOFF_LATE2:
                image = source.copy()
                claimed = []
                for atom, identity in LATE1_HELD.items():
                    box = _mask_box(late1, LATE1_START, frame_idx, atom)
                    if not _reasonable(box):
                        continue
                    _draw(image, box, identity)
                    claimed.append(box)
                    rows.append({"frame_idx": frame_idx, "identity_id": identity, "bbox": [round(v, 1) for v in box]})
                people = []
                for _, box in tracklets.get(frame_idx, []):
                    if not _reasonable(box):
                        continue
                    if any(abs(box[0] - c[0]) < 20 and abs(box[1] - c[1]) < 20 for c in claimed):
                        continue
                    people.append(box)
                candidates = [(b, _desc(source, b)) for b in people if _desc(source, b) is not None]
                for memory, name in ((p03, "P03"), (p04, "P04")):
                    dec, _ = reacquire_pair(memory, dummy, candidates, frame_idx=frame_idx, maximum_appearance=0.45, minimum_margin=0.06)
                    if dec.bbox is None or not _reasonable(dec.bbox):
                        continue
                    _draw(image, dec.bbox, name)
                    rows.append({"frame_idx": frame_idx, "identity_id": name, "bbox": [round(v, 1) for v in dec.bbox]})
                    if name == "P03":
                        p03 = IdentityMemory("P03", p03.descriptor, dec.bbox, frame_idx, dec.bbox[3] - dec.bbox[1])
                    else:
                        p04 = IdentityMemory("P04", p04.descriptor, dec.bbox, frame_idx, dec.bbox[3] - dec.bbox[1])
                    claimed.append(dec.bbox)
                    candidates = [(b, d) for b, d in candidates if abs(b[0] - dec.bbox[0]) >= 20]
            else:
                image = source.copy()
                for atom, identity in LATE2_HELD.items():
                    box = _mask_box(late2, LATE2_START, frame_idx, atom)
                    if not _reasonable(box):
                        continue
                    _draw(image, box, identity)
                    rows.append({"frame_idx": frame_idx, "identity_id": identity, "bbox": [round(v, 1) for v in box]})
            cv2.putText(image, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
        baseline.release()
    _encode_h264(raw, h264)
    (args.output / "assignments.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    counts = {k: sum(r["identity_id"] == k for r in rows) for k in ("P03", "P04", "P09", "P11", "P12")}
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "advisory_only": True,
                "test10_opened": False,
                "p11_rejected": "non_player_board_or_referee",
                "p12_suppressed": "same_person_as_p09",
                "counts": counts,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
