"""Build bounded SAM2 requests for crowded events without assigning identity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    sha256_file,
)


class Sam2OcclusionTriggerError(ReadinessError):
    """Crowded-event trigger inputs are incomplete or unsafe."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def build(
    candidates: Path,
    source_manifest: Path,
    *,
    minimum_repeat_frames: int = 3,
    frames_before: int = 10,
    frames_after: int = 20,
    max_requests_per_game: int = 5,
) -> tuple[list[dict], dict]:
    _reject_test10(candidates, "SAM2 occlusion trigger candidates")
    _reject_test10(source_manifest, "SAM2 occlusion trigger manifest")
    if minimum_repeat_frames < 2 or frames_before < 0 or frames_after < 1 or max_requests_per_game < 1:
        raise Sam2OcclusionTriggerError("invalid SAM2 trigger parameters")
    manifest = _read_json(source_manifest, "SAM2 trigger source manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("advisory_only") is not True
        or manifest.get("production_change_allowed") is not False
        or manifest.get("training_allowed") is not False
        or manifest.get("test10_opened") is not False
    ):
        raise Sam2OcclusionTriggerError("SAM2 trigger source safety mismatch")
    binding = (manifest.get("outputs") or {}).get(candidates.name)
    if binding != sha256_file(candidates):
        raise Sam2OcclusionTriggerError("SAM2 trigger candidate checksum mismatch")

    selected: list[dict] = []
    seen: set[str] = set()
    counts: dict[str, int] = {}
    for row in sorted(
        _read_jsonl(candidates, "SAM2 trigger candidates"),
        key=lambda value: (str(value.get("game", "")), int(value.get("frame_idx", -1)), str(value.get("candidate_id", ""))),
    ):
        _reject_test10(row, "SAM2 trigger candidate")
        candidate_id = str(row.get("candidate_id", ""))
        game = str(row.get("game", ""))
        frame = int(row.get("frame_idx", -1))
        bbox = row.get("production_bbox")
        repeat = int(row.get("frames_with_two_plus", 0))
        if not candidate_id or not game or frame < 0 or candidate_id in seen:
            raise Sam2OcclusionTriggerError("invalid or duplicate SAM2 trigger candidate")
        seen.add(candidate_id)
        if not isinstance(bbox, list) or len(bbox) != 4 or not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
            raise Sam2OcclusionTriggerError("invalid SAM2 trigger production bbox")
        if repeat < minimum_repeat_frames or counts.get(game, 0) >= max_requests_per_game:
            continue
        counts[game] = counts.get(game, 0) + 1
        selected.append({
            "advisory_only": True,
            "candidate_id": candidate_id,
            "frames_after": frames_after,
            "frames_before": frames_before,
            "game": game,
            "identity_assignment_allowed": False,
            "identity_status": "unknown",
            "pose_evidence_policy": "advisory_only_never_terminate_sam2_alone",
            "production_bbox": bbox,
            "production_change_allowed": False,
            "requested_operations": ["full_frame_visible_instance_seeding", "multi_object_sam2_propagation"],
            "seed_policy": "separate_role_consistent_visible_person_instances",
            "target_frame": frame,
            "trigger_reason": "repeated_multi_person_evidence",
        })
    summary = {
        "candidate_events": len(seen),
        "games": len(counts),
        "requests": len(selected),
        "parameters": {
            "frames_after": frames_after,
            "frames_before": frames_before,
            "max_requests_per_game": max_requests_per_game,
            "minimum_repeat_frames": minimum_repeat_frames,
        },
    }
    return selected, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-repeat-frames", default=3, type=int)
    parser.add_argument("--frames-before", default=10, type=int)
    parser.add_argument("--frames-after", default=20, type=int)
    parser.add_argument("--max-requests-per-game", default=5, type=int)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise Sam2OcclusionTriggerError(f"output already exists: {args.output}")
        requests, summary = build(
            args.candidates.resolve(), args.source_manifest.resolve(),
            minimum_repeat_frames=args.minimum_repeat_frames,
            frames_before=args.frames_before, frames_after=args.frames_after,
            max_requests_per_game=args.max_requests_per_game,
        )
        args.output.mkdir(parents=True)
        requests_path = args.output / "sam2_requests.jsonl"
        report_path = args.output / "report.json"
        _write_jsonl(requests_path, requests)
        _write_json(report_path, summary)
        _write_json(args.output / "manifest.json", {
            "advisory_only": True,
            "identity_assignment_allowed": False,
            "inputs": {
                "candidates": {"path": str(args.candidates.resolve()), "sha256": sha256_file(args.candidates.resolve())},
                "source_manifest": {"path": str(args.source_manifest.resolve()), "sha256": sha256_file(args.source_manifest.resolve())},
            },
            "outputs": {"report.json": sha256_file(report_path), "sam2_requests.jsonl": sha256_file(requests_path)},
            "production_change_allowed": False,
            "schema_version": 1,
            "summary": summary,
            "test10_opened": False,
            "training_allowed": False,
        })
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0
    except (Sam2OcclusionTriggerError, ReadinessError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"SAM2 occlusion trigger build failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
