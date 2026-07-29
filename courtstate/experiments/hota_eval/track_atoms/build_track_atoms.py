"""Build identity-unassigned track atoms from reviewed boundary ledgers.

The output deliberately removes active ``gid`` and frozen ``team`` fields.
They are retained as ``source_gid`` and ``source_team`` for provenance only,
so a polluted upstream identity cannot silently become a training label.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from detect_contiguous_track_drift import load_rows, tracklet_key_of
from detect_track_atom_boundaries import frame_of, sha256_file

BoundaryDecision = Literal["different_identity", "uncertain"]


@dataclass(frozen=True)
class Boundary:
    tracklet_key: str
    left_frame: int
    right_frame: int
    decision: BoundaryDecision
    unknown_start: int | None
    unknown_end: int | None
    source_ledger: str

    @property
    def right_atom_start(self) -> int:
        return self.unknown_end + 1 if self.unknown_end is not None else self.right_frame


def boundary_from_event(event: dict, source_ledger: str) -> Boundary | None:
    label = event.get("label")
    if label == "same_identity":
        return None
    if label not in {"different_identity", "uncertain"}:
        raise ValueError(f"unsupported boundary label {label!r} in {source_ledger}")

    if "left_stable_frame" in event and "right_stable_frame" in event:
        left_frame = int(event["left_stable_frame"])
        right_frame = int(event["right_stable_frame"])
    elif "left_frame" in event and "right_frame" in event:
        left_frame = int(event["left_frame"])
        right_frame = int(event["right_frame"])
    elif "split_after_frame" in event:
        left_frame = int(event["split_after_frame"])
        right_frame = left_frame + 1
    else:
        raise ValueError(f"boundary event has no frame pair in {source_ledger}: {event}")

    unknown_start = event.get("unknown_frame_start")
    unknown_end = event.get("unknown_frame_end")
    if (unknown_start is None) != (unknown_end is None):
        raise ValueError(f"unknown transition range must have both endpoints in {source_ledger}")
    if unknown_start is not None:
        unknown_start = int(unknown_start)
        unknown_end = int(unknown_end)
        if unknown_end < unknown_start:
            raise ValueError(f"invalid unknown transition range in {source_ledger}")
        if left_frame >= unknown_start or right_frame <= unknown_end:
            raise ValueError(f"stable boundary frames conflict with unknown range in {source_ledger}")

    return Boundary(
        tracklet_key=str(event["tracklet_key"]),
        left_frame=left_frame,
        right_frame=right_frame,
        decision=label,
        unknown_start=unknown_start,
        unknown_end=unknown_end,
        source_ledger=source_ledger,
    )


def load_boundaries(paths: list[Path]) -> list[Boundary]:
    by_key: dict[tuple[str, int, int], Boundary] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        events = payload.get("events")
        if not isinstance(events, list):
            raise ValueError(f"ledger events must be an array: {path}")
        for event in events:
            boundary = boundary_from_event(event, str(path))
            if boundary is None:
                continue
            key = (boundary.tracklet_key, boundary.left_frame, boundary.right_frame)
            previous = by_key.get(key)
            if previous is not None:
                previous_decision = (
                    previous.decision,
                    previous.unknown_start,
                    previous.unknown_end,
                )
                boundary_decision = (
                    boundary.decision,
                    boundary.unknown_start,
                    boundary.unknown_end,
                )
                if previous_decision != boundary_decision:
                    raise ValueError(f"conflicting reviewed boundary decisions for {key}")
                continue
            by_key[key] = boundary
    return sorted(by_key.values(), key=lambda item: (item.tracklet_key, item.right_atom_start))


def _validate_boundaries(boundaries: list[Boundary]) -> None:
    by_tracklet: dict[str, list[Boundary]] = {}
    for boundary in boundaries:
        by_tracklet.setdefault(boundary.tracklet_key, []).append(boundary)
    for tracklet_key, items in by_tracklet.items():
        previous_end: int | None = None
        for boundary in sorted(items, key=lambda item: item.right_atom_start):
            interval_start = (
                boundary.unknown_start
                if boundary.unknown_start is not None
                else boundary.left_frame + 1
            )
            interval_end = (
                boundary.unknown_end
                if boundary.unknown_end is not None
                else boundary.right_frame - 1
            )
            if previous_end is not None and interval_start <= previous_end:
                raise ValueError(f"overlapping boundary intervals for {tracklet_key}")
            previous_end = max(interval_start, interval_end)


def identity_unassigned_row(row: dict) -> dict:
    output = dict(row)
    if "gid" in output:
        output["source_gid"] = output.pop("gid")
    if "team" in output:
        output["source_team"] = output.pop("team")
    output["identity_assignment_status"] = "unassigned"
    output["identity_eligible"] = False
    return output


def build_atoms(tracklets: list[dict], boundaries: list[Boundary]) -> tuple[list[dict], dict]:
    _validate_boundaries(boundaries)
    boundaries_by_tracklet: dict[str, list[Boundary]] = {}
    for boundary in boundaries:
        boundaries_by_tracklet.setdefault(boundary.tracklet_key, []).append(boundary)

    seen_frames: set[tuple[str, int]] = set()
    output_rows = []
    used_boundaries: set[Boundary] = set()
    atom_ranges: dict[str, list[int]] = {}
    unknown_rows = 0
    for source_row in sorted(tracklets, key=lambda row: (tracklet_key_of(row), frame_of(row))):
        tracklet_key = tracklet_key_of(source_row)
        frame_idx = frame_of(source_row)
        key = (tracklet_key, frame_idx)
        if key in seen_frames:
            raise ValueError(f"duplicate raw-track frame: {tracklet_key} frame {frame_idx}")
        seen_frames.add(key)

        row = identity_unassigned_row(source_row)
        row["raw_tracklet_key"] = tracklet_key
        matching = boundaries_by_tracklet.get(tracklet_key, [])
        unknown_boundary = next(
            (
                boundary
                for boundary in matching
                if boundary.unknown_start is not None
                and boundary.unknown_start <= frame_idx <= int(boundary.unknown_end)
            ),
            None,
        )
        if unknown_boundary is not None:
            used_boundaries.add(unknown_boundary)
            row["track_atom_id"] = None
            row["atom_state"] = "unknown_transition"
            row["boundary_decision"] = unknown_boundary.decision
            unknown_rows += 1
            output_rows.append(row)
            continue

        prior_boundaries = [boundary for boundary in matching if frame_idx >= boundary.right_atom_start]
        atom_index = len(prior_boundaries)
        atom_id = f"{tracklet_key}#a{atom_index:02d}"
        row["track_atom_id"] = atom_id
        row["atom_state"] = "stable_unassigned"
        if prior_boundaries:
            last_boundary = prior_boundaries[-1]
            used_boundaries.add(last_boundary)
            if frame_idx == last_boundary.right_atom_start:
                row["boundary_before"] = last_boundary.decision
        span = atom_ranges.setdefault(atom_id, [frame_idx, frame_idx])
        span[0] = min(span[0], frame_idx)
        span[1] = max(span[1], frame_idx)
        output_rows.append(row)

    input_tracklets = {tracklet_key_of(row) for row in tracklets}
    in_scope_boundaries = {
        boundary
        for boundary in boundaries
        if boundary.tracklet_key in input_tracklets
        and any(
            frame_of(row)
            >= (
                boundary.unknown_start
                if boundary.unknown_start is not None
                else boundary.right_atom_start
            )
            for row in tracklets
            if tracklet_key_of(row) == boundary.tracklet_key
        )
    }
    summary = {
        "input_rows": len(tracklets),
        "output_rows": len(output_rows),
        "raw_tracklets": len(input_tracklets),
        "track_atoms": len(atom_ranges),
        "stable_rows": len(output_rows) - unknown_rows,
        "unknown_transition_rows": unknown_rows,
        "reviewed_boundaries": len(boundaries),
        "in_scope_boundaries": len(in_scope_boundaries),
        "used_boundaries": len(used_boundaries),
        "different_identity_boundaries": sum(
            boundary.decision == "different_identity" for boundary in in_scope_boundaries
        ),
        "uncertain_boundaries": sum(boundary.decision == "uncertain" for boundary in in_scope_boundaries),
        "active_gid_fields": sum("gid" in row for row in output_rows),
        "identity_eligible_rows": sum(bool(row["identity_eligible"]) for row in output_rows),
    }
    atoms = [
        {"track_atom_id": atom_id, "frame_start": span[0], "frame_end": span[1]}
        for atom_id, span in sorted(atom_ranges.items())
    ]
    return output_rows, {"summary": summary, "atoms": atoms}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    boundaries = load_boundaries(args.ledger)
    rows, result = build_atoms(load_rows(args.tracklets), boundaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "policy": "atoms carry no active global identity; unknown transition rows are excluded",
        "inputs": {
            "tracklets": {"path": str(args.tracklets), "sha256": sha256_file(args.tracklets)},
            "ledgers": [
                {"path": str(path), "sha256": sha256_file(path)} for path in args.ledger
            ],
        },
        **result,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = result["summary"]
    print(
        f"wrote {summary['track_atoms']} identity-unassigned atoms and "
        f"{summary['unknown_transition_rows']} unknown transition rows",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
