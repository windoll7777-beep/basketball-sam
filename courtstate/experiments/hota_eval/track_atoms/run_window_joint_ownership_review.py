"""Solve and rematerialize a complete anonymous ownership review window."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

TRACK_ATOMS = Path(__file__).resolve().parent
if str(TRACK_ATOMS) not in sys.path:
    sys.path.insert(0, str(TRACK_ATOMS))

from build_window_joint_ownership_inputs import (
    build_window_joint_ownership_inputs,
    load_bootstrap_owners,
    load_jsonl,
    reject_sealed_path,
    rejected_owners,
    registered_owners,
)
from materialize_window_joint_ownership_video import (
    assignment_boxes_from_instances,
    read_video_frames,
    render_annotated_window_video,
)
from window_joint_anonymous_ownership_solver import solve_window_joint_anonymous_ownership


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _encode_h264(source: Path, output: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(output),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg h264 encode failed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--bootstrap", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-start", type=int, default=90)
    parser.add_argument("--frame-end", type=int, default=177)
    args = parser.parse_args(argv)
    reject_sealed_path(vars(args))
    if args.output.exists():
        raise ValueError("output already exists")
    if args.frame_start < 0 or args.frame_end < args.frame_start:
        raise ValueError("invalid frame window")

    rows = load_jsonl(args.tracklets)
    owners = load_bootstrap_owners(args.bootstrap)
    frames = read_video_frames(args.video, args.frame_start, args.frame_end)
    inputs = build_window_joint_ownership_inputs(
        rows,
        owners,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        frames=frames,
    )
    report = solve_window_joint_anonymous_ownership(inputs)
    rejected = tuple(row.identity_id for row in rejected_owners(owners))
    instances_by_frame = {
        frame.frame_idx: {instance.instance_id: instance.bbox for instance in frame.instances}
        for frame in inputs
    }
    assigned_ids = {
        frame.frame_idx: {row.instance_id for row in result.assignments if row.instance_id is not None}
        for frame, result in zip(inputs, report.frames)
    }
    unlabeled = {
        frame.frame_idx: [
            tuple(int(value) for value in instance.bbox)
            for instance in frame.instances
            if instance.instance_id not in assigned_ids[frame.frame_idx]
            and instance.seed_status == "player_candidate"
        ]
        for frame in inputs
    }
    overlay = assignment_boxes_from_instances(report, instances_by_frame)
    args.output.mkdir(parents=True)
    raw_video = args.output / f"test9-f{args.frame_start:03d}-f{args.frame_end:03d}-joint-owner.mp4"
    h264_video = args.output / f"test9-f{args.frame_start:03d}-f{args.frame_end:03d}-joint-owner-h264.mp4"
    written = render_annotated_window_video(
        report,
        frames,
        overlay,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        output=raw_video,
        rejected_identity_ids=rejected,
        unlabeled_boxes=unlabeled,
    )
    _encode_h264(raw_video, h264_video)

    assignments = [
        {
            "frame_idx": result.frame_idx,
            "identity_id": row.identity_id,
            "instance_id": row.instance_id,
            "status": row.status,
            "cost": row.cost,
            "margin": row.margin,
            "memory_update_allowed": row.memory_update_allowed,
            "identity_transfer": row.identity_transfer,
            "reason": row.reason,
        }
        for result in report.frames
        for row in result.assignments
    ]
    assignments_path = args.output / "assignments.jsonl"
    assignments_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in assignments),
        encoding="utf-8",
    )
    report_payload = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "production_promotion_allowed": False,
        "physical_identity_claimed": False,
        "physical_owner_review": None,
        "owner_review_status": "pending",
        "test10_opened": False,
        "frame_range": [args.frame_start, args.frame_end],
        "identities": list(report.identities),
        "rejected_seeds": [
            {
                "identity_id": row.identity_id,
                "sam_object_id": row.sam_object_id,
                "status": row.status,
                "reason": "not_registered_player_tracker_owner",
            }
            for row in rejected_owners(owners)
        ],
        "registered_owners": [
            {
                "identity_id": row.identity_id,
                "sam_object_id": row.sam_object_id,
                "tracklet_id": row.tracklet_id,
            }
            for row in registered_owners(owners)
        ],
        "summary": {
            "frames": written,
            "assigned_decisions": report.assigned_decisions,
            "dormant_decisions": report.dormant_decisions,
            "pending_decisions": report.pending_decisions,
            "collision_count": report.collision_count,
            "non_player_assigned": report.non_player_assigned,
            "forced_assignment": report.forced_assignment,
            "memory_updated_on_conflict": report.memory_updated_on_conflict,
            "hysteresis_blocked_switches": report.hysteresis_blocked_switches,
            "tracker_consistency_conflicts": report.tracker_consistency_conflicts,
            "false_human_seed_rejected": report.false_human_seed_rejected + len(rejected),
        },
        "machine_invariants_ok": (
            report.collision_count == 0
            and report.non_player_assigned == 0
            and report.forced_assignment == 0
            and report.memory_updated_on_conflict == 0
        ),
    }
    report_path = args.output / "report.json"
    _write_json(report_path, report_payload)
    manifest = {
        "advisory_only": True,
        "identity_assignment_allowed": False,
        "production_promotion_allowed": False,
        "test10_opened": False,
        "unseen_claim": False,
        "source_video": str(args.video),
        "frame_range": [args.frame_start, args.frame_end],
        "written_frames": written,
        "inputs": {
            "tracklets": {"path": str(args.tracklets), "sha256": _sha256(args.tracklets)},
            "bootstrap": {"path": str(args.bootstrap), "sha256": _sha256(args.bootstrap)},
            "video": {"path": str(args.video), "sha256": _sha256(args.video)},
        },
        "outputs": {
            "report": {"path": str(report_path), "sha256": _sha256(report_path)},
            "assignments": {"path": str(assignments_path), "sha256": _sha256(assignments_path)},
            "video": {"path": str(raw_video), "sha256": _sha256(raw_video)},
            "video_h264": {"path": str(h264_video), "sha256": _sha256(h264_video)},
        },
        "notes": [
            "Tracker/detection boxes cover the full closed window; SAM archives are not required.",
            "tracker_consistency_conflicts is diagnostic only and is not physical-identity accuracy.",
            "Old bidirectional video remains owner rejected and is not a baseline.",
        ],
    }
    _write_json(args.output / "manifest.json", manifest)
    print(json.dumps(report_payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
