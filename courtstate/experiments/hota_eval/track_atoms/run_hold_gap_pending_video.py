"""Keep the held v2 video, but do not mint P14/P15 after the late2 gap."""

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

from materialize_window_joint_ownership_video import IDENTITY_COLORS, read_video_frames


# late1 visual labels in the owner-preferred v2 video, carried across
# the frozen late1→late2 linked pairs. Unlinked late2-1 / late2-8 were P14/P15.
LATE2_HELD = {
    2: "P07",
    3: "P12",
    4: "P10",
    5: "P06",
    6: "P01",
    7: "P05",
    9: "P08",
}
SUPPRESSED = {1: "P14", 8: "P15"}
HANDOFF = 241
LATE2_START = 210


def _reject_sealed(value: object) -> None:
    if "test" + "10" in str(value).lower():
        raise ValueError("sealed input rejected")


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def _draw(image: np.ndarray, box: tuple[int, int, int, int], identity: str) -> None:
    color = IDENTITY_COLORS.get(identity, (0, 255, 0))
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
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--baseline-video", required=True, type=Path)
    parser.add_argument("--late2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    _reject_sealed(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")

    baseline = cv2.VideoCapture(str(args.baseline_video))
    if not baseline.isOpened():
        raise RuntimeError("cannot open baseline hold video")
    source_frames = read_video_frames(args.source_video, 0, 299)
    archive = np.load(args.late2 / "masks.npz")
    args.output.mkdir(parents=True)
    raw = args.output / "test9-window-owner-hold-gap-pending.mp4"
    h264 = args.output / "test9-window-owner-hold-gap-pending-h264.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {raw}")
    rows = []
    try:
        for frame_idx in range(300):
            if frame_idx < HANDOFF:
                ok, image = baseline.read()
                if not ok:
                    raise ValueError("incomplete baseline video")
                writer.write(image)
                continue
            baseline.read()
            image = source_frames[frame_idx].copy()
            local = frame_idx - LATE2_START
            for atom, identity in LATE2_HELD.items():
                key = f"f{local}_a{atom}"
                if key not in archive.files:
                    continue
                box = _bbox(np.asarray(archive[key], dtype=bool))
                if box is None:
                    continue
                _draw(image, box, identity)
                rows.append({"frame_idx": frame_idx, "atom_id": f"late2-{atom}", "identity_id": identity, "bbox": list(box)})
            cv2.putText(image, f"F{frame_idx:03d}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
        baseline.release()
    _encode_h264(raw, h264)
    (args.output / "assignments.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    (args.output / "report.json").write_text(
        json.dumps(
            {
                "advisory_only": True,
                "test10_opened": False,
                "identity_assignment_allowed": False,
                "baseline": str(args.baseline_video),
                "handoff": HANDOFF,
                "held_late2": LATE2_HELD,
                "suppressed": SUPPRESSED,
                "policy": "lost_identity_stays_pending_no_new_id",
                "owner_review_status": "pending",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"handoff": HANDOFF, "suppressed": SUPPRESSED, "late2_rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
