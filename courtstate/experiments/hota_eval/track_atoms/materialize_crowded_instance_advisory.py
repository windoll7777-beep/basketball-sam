"""Materialize reviewed automatic masks as identity-unassigned advisory instances."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    _read_json,
    _read_jsonl,
    _reject_test10,
    sha256_file,
)


class CrowdedInstanceAdvisoryError(ReadinessError):
    """The reviewed mask seed is incomplete, inconsistent, or unsafe."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def materialize(seed: Path, source_events: Path) -> tuple[list[dict], dict]:
    _reject_test10(seed, "crowded-instance reviewed mask seed")
    manifest = _read_json(seed / "manifest.json", "reviewed mask seed manifest")
    if (
        manifest.get("annotation_kind") != "owner_reviewed_auto_visible_mask_seed"
        or manifest.get("advisory_only") is not True
        or manifest.get("instance_gold") is not False
        or manifest.get("training_allowed") is not False
        or manifest.get("evaluation_allowed") is not False
        or manifest.get("production_change_allowed") is not False
        or manifest.get("test10_opened") is not False
    ):
        raise CrowdedInstanceAdvisoryError("reviewed mask seed safety mismatch")
    items_path = seed / "annotation_items.jsonl"
    items = _read_jsonl(items_path, "reviewed mask annotation items")
    if len(items) != manifest.get("instance_masks"):
        raise CrowdedInstanceAdvisoryError("instance mask count mismatch")
    _reject_test10(source_events, "crowded-instance source events")
    event_rows = _read_jsonl(source_events, "crowded-instance source events")
    events = {str(row.get("candidate_id")): row for row in event_rows}
    if len(events) != len(event_rows) or "None" in events:
        raise CrowdedInstanceAdvisoryError("source event candidate_id mismatch")

    archives: dict[Path, object] = {}
    rows: list[dict] = []
    seen: set[tuple[str, int, str]] = set()
    try:
        for item in items:
            _reject_test10(item, "reviewed mask annotation item")
            if (
                item.get("annotation_kind") != manifest["annotation_kind"]
                or item.get("instance_gold") is not False
                or item.get("training_eligible") is not False
                or item.get("category") != "player"
            ):
                raise CrowdedInstanceAdvisoryError("annotation item safety mismatch")
            game = str(item["game"])
            frame = int(item["source_frame"])
            local_id = str(item["anonymous_local_id"])
            candidate_id = str(item["candidate_id"])
            event = events.get(candidate_id)
            if event is None or event.get("identity_decision") != "unassigned":
                raise CrowdedInstanceAdvisoryError(f"missing identity-unassigned source event: {candidate_id}")
            source_tracklet_id = int(event["tracklet_id"])
            unique = (game, frame, local_id)
            if unique in seen:
                raise CrowdedInstanceAdvisoryError(f"duplicate advisory instance: {unique}")
            seen.add(unique)
            archive_path = seed / str(item["mask_archive"])
            if seed.resolve() not in archive_path.resolve().parents:
                raise CrowdedInstanceAdvisoryError("mask archive escapes seed directory")
            if archive_path not in archives:
                archives[archive_path] = np.load(archive_path, allow_pickle=False)
            archive = archives[archive_path]
            key = str(item["mask_key"])
            if key not in archive.files:
                raise CrowdedInstanceAdvisoryError(f"missing mask key: {key}")
            mask = np.asarray(archive[key], dtype=bool)
            if mask.ndim != 2 or not mask.any():
                raise CrowdedInstanceAdvisoryError(f"invalid visible mask: {key}")
            ys, xs = np.nonzero(mask)
            rows.append({
                "advisory_instance_id": f"{game}:f{frame}:{local_id}",
                "advisory_only": True,
                "anonymous_local_id": local_id,
                "category": "player",
                "frame_idx": frame,
                "game": game,
                "identity_id": None,
                "identity_status": "unknown",
                "mask_area": int(mask.sum()),
                "mask_archive": str(archive_path),
                "mask_key": key,
                "production_change_allowed": False,
                "source_candidate_id": str(item["candidate_id"]),
                "source_tracklet_id": source_tracklet_id,
                "visible_bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            })
    finally:
        for archive in archives.values():
            archive.close()
    rows.sort(key=lambda row: (row["game"], row["frame_idx"], row["anonymous_local_id"]))
    summary = {
        "events": len({row["source_candidate_id"] for row in rows}),
        "frames": len({(row["game"], row["frame_idx"]) for row in rows}),
        "identity_unknown_instances": len(rows),
        "instance_gold": False,
    }
    return rows, {
        "annotation_items": {"path": str(items_path), "sha256": sha256_file(items_path)},
        "source_events": {"path": str(source_events), "sha256": sha256_file(source_events)},
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=Path)
    parser.add_argument("--source-events", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise CrowdedInstanceAdvisoryError(f"output already exists: {args.output}")
        rows, result = materialize(args.seed.resolve(), args.source_events.resolve())
        args.output.mkdir(parents=True)
        instances = args.output / "crowded_instances_advisory.jsonl"
        report = args.output / "report.json"
        _write_jsonl(instances, rows)
        _write_json(report, result["summary"])
        _write_json(args.output / "manifest.json", {
            "advisory_only": True,
            "evaluation_allowed": False,
            "identity_assignment_allowed": False,
            "inputs": {"annotation_items": result["annotation_items"], "seed_manifest": {"path": str(args.seed / "manifest.json"), "sha256": sha256_file(args.seed / "manifest.json")}, "source_events": result["source_events"]},
            "instance_gold": False,
            "outputs": {"crowded_instances_advisory.jsonl": sha256_file(instances), "report.json": sha256_file(report)},
            "production_change_allowed": False,
            "schema_version": 1,
            "summary": result["summary"],
            "test10_opened": False,
            "training_allowed": False,
        })
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    except (CrowdedInstanceAdvisoryError, ReadinessError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"crowded-instance advisory materialization failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
