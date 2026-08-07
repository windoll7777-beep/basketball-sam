"""Materialize blind role review crops for owner-preselected frame ranges.

The role dry-run (research §10) proved the review pipeline works but only saw
on-court players, because the reused simultaneous frames are dense-player
frames.  To get non-player negatives (referee / sideline / staff) we need
frames the owner manually picked from the raw video.  The detector does NOT
output a referee class, but it DOES detect referees as ``cls=player`` boxes
(verified on test11 t17: 12 observations), so once the owner points at a frame
range that contains a referee, every detection box in that range — including
the referee — becomes a blind review crop.

This module is the pure-function core of path B (strategy 4a):

* it never decides role — it only decodes owner-given frame ranges and crops
  every production-tracklet box that falls inside them;
* to keep the review small, it picks one representative frame per tracklet
  (the median frame in range) rather than every observation;
* every decoded source frame is SHA-bound, and every crop carries its source
  frame checksum, so the package stays reproducible and leak-free;
* test10 is rejected anywhere it appears.

It does not read any annotation and changes no production behaviour.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from detect_track_atom_boundaries import sha256_file

MISSING = "missing"


class HardSampleError(RuntimeError):
    """A frozen input is invalid, incomplete, or has drifted."""


@dataclass(frozen=True)
class TrackletRangePick:
    """One representative (tracklet, frame) chosen from an owner frame range."""

    game: str
    tracklet_id: int
    frame_idx: int
    bbox: tuple[int, int, int, int]
    frame_range: tuple[int, int]


def _read_jsonl(path: Path, description: str) -> tuple[dict, ...]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HardSampleError(f"{description} unreadable: {exc}") from exc
    rows: list[dict] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HardSampleError(
                f"{description} line {line_number} invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise HardSampleError(f"{description} line {line_number} not an object")
        rows.append(row)
    return tuple(rows)


def _reject_test10(value: object, description: str) -> None:
    if "test10" in str(value).lower():
        raise HardSampleError(f"sealed test10 forbidden in {description}: {value}")


def _bbox(row: Mapping[str, object]) -> tuple[int, int, int, int]:
    try:
        return (
            int(row["x1"]),
            int(row["y1"]),
            int(row["x2"]),
            int(row["y2"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HardSampleError(f"tracklet row missing valid bbox: {exc}") from exc


def select_representative_picks(
    *,
    tracklet_rows: Iterable[Mapping[str, object]],
    game: str,
    frame_ranges: Iterable[tuple[int, int]],
) -> tuple[TrackletRangePick, ...]:
    """Pick one representative frame per (tracklet, range) inside owner ranges.

    For each owner frame range, group the production-tracklet observations that
    fall in range by ``tracklet_id``, and take the median frame of each group.
    A tracklet appearing in two ranges yields two picks (they are genuinely
    different time windows).  No role decision is made here.
    """
    _reject_test10(game, "hard sample game")
    ranges = [(int(lo), int(hi)) for lo, hi in frame_ranges]
    for lo, hi in ranges:
        if hi < lo:
            raise HardSampleError(f"{game} frame range hi<lo: {(lo, hi)}")
    by_tracklet: dict[tuple[int, tuple[int, int]], list[dict]] = collections.defaultdict(list)
    for row in tracklet_rows:
        try:
            frame_idx = int(row["frame_idx"])
            tracklet_id = int(row["tracklet_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HardSampleError(f"tracklet row missing frame_idx/tracklet_id: {exc}") from exc
        for span in ranges:
            if span[0] <= frame_idx <= span[1]:
                by_tracklet[(tracklet_id, span)].append(dict(row))
                break
    picks: list[TrackletRangePick] = []
    for (tracklet_id, span), rows in sorted(by_tracklet.items()):
        rows.sort(key=lambda r: int(r["frame_idx"]))
        median_row = rows[len(rows) // 2]
        picks.append(
            TrackletRangePick(
                game=game,
                tracklet_id=tracklet_id,
                frame_idx=int(median_row["frame_idx"]),
                bbox=_bbox(median_row),
                frame_range=span,
            )
        )
    return tuple(picks)


def decode_frames(
    *,
    video_path: Path,
    frame_indices: Iterable[int],
    work_dir: Path,
    jpeg_quality: int = 95,
) -> dict[int, tuple[Path, str]]:
    """Decode specific frames from a video to JPEG and return (path, sha256).

    Frames are written to ``work_dir`` named ``f<index:06d>.jpg``, then
    SHA256-hashed on the written bytes.  The caller binds these hashes into the
    review manifest so the package is reproducible byte-for-byte.  Missing
    frames raise — we never substitute a neighbour frame silently, and we never
    silently fall back to CPU (decoding is already CPU here, no GPU involved).
    """
    import cv2  # deferred: heavy import

    _reject_test10(video_path, "hard sample video")
    wanted = sorted(set(int(i) for i in frame_indices))
    if not wanted:
        raise HardSampleError("no frames requested for decode")
    work_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HardSampleError(f"cannot open video: {video_path}")
    out: dict[int, tuple[Path, str]] = {}
    wanted_set = set(wanted)
    try:
        frame_no = 0
        max_wanted = wanted[-1]
        while frame_no <= max_wanted:
            ok, frame = cap.read()
            if not ok:
                raise HardSampleError(
                    f"video ended before frame {max_wanted}: {video_path}"
                )
            if frame_no in wanted_set:
                frame_path = work_dir / f"f{frame_no:06d}.jpg"
                if not cv2.imwrite(
                    str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                ):
                    raise HardSampleError(f"cannot write frame {frame_no}: {frame_path}")
                out[frame_no] = (frame_path, sha256_file(frame_path))
            frame_no += 1
    finally:
        cap.release()
    missing = wanted_set - set(out)
    if missing:
        raise HardSampleError(f"failed to decode frames: {sorted(missing)}")
    return out
