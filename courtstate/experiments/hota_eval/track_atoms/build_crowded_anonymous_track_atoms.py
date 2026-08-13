"""Build short anonymous track atoms from checksum-bound crowded-instance advisory rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, sha256_file


class CrowdedAnonymousAtomError(ReadinessError):
    """Crowded advisory rows cannot safely form anonymous local atoms."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def build(advisory: Path) -> tuple[list[dict], list[dict], dict]:
    _reject_test10(advisory, "crowded-instance advisory")
    manifest = _read_json(advisory / "manifest.json", "crowded advisory manifest")
    rows_path = advisory / "crowded_instances_advisory.jsonl"
    outputs = manifest.get("outputs") or {}
    if (
        manifest.get("schema_version") != 1
        or manifest.get("advisory_only") is not True
        or manifest.get("identity_assignment_allowed") is not False
        or manifest.get("instance_gold") is not False
        or manifest.get("training_allowed") is not False
        or manifest.get("evaluation_allowed") is not False
        or manifest.get("production_change_allowed") is not False
        or manifest.get("test10_opened") is not False
        or outputs.get("crowded_instances_advisory.jsonl") != sha256_file(rows_path)
    ):
        raise CrowdedAnonymousAtomError("crowded advisory safety or checksum mismatch")
    source = _read_jsonl(rows_path, "crowded advisory instances")
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int, str]] = set()
    for row in source:
        _reject_test10(row, "crowded advisory instance")
        local_id = str(row.get("anonymous_local_id", ""))
        game = str(row.get("game", ""))
        frame = int(row["frame_idx"])
        key = (game, frame, local_id)
        bbox = row.get("visible_bbox_xyxy")
        if (
            not local_id
            or row.get("advisory_only") is not True
            or row.get("production_change_allowed") is not False
            or row.get("identity_status") != "unknown"
            or row.get("identity_id") is not None
            or not isinstance(bbox, list)
            or len(bbox) != 4
            or not (bbox[0] < bbox[2] and bbox[1] < bbox[3])
        ):
            raise CrowdedAnonymousAtomError("unsafe crowded advisory instance")
        if key in seen:
            raise CrowdedAnonymousAtomError(f"duplicate crowded observation: {key}")
        seen.add(key)
        grouped[local_id].append(row)

    observations: list[dict] = []
    atoms: list[dict] = []
    for local_id in sorted(grouped):
        group = sorted(grouped[local_id], key=lambda row: int(row["frame_idx"]))
        games = {str(row["game"]) for row in group}
        candidates = {str(row["source_candidate_id"]) for row in group}
        source_tracks = {int(row["source_tracklet_id"]) for row in group}
        frames = [int(row["frame_idx"]) for row in group]
        if len(games) != 1 or len(candidates) != 1 or len(source_tracks) != 1:
            raise CrowdedAnonymousAtomError(f"anonymous atom provenance mismatch: {local_id}")
        if frames != list(range(frames[0], frames[-1] + 1)):
            raise CrowdedAnonymousAtomError(f"anonymous atom is not frame-contiguous: {local_id}")
        game = next(iter(games))
        atom_id = "crowded-anon-" + hashlib.sha256(f"{game}:{local_id}".encode()).hexdigest()[:16]
        for row in group:
            observations.append({
                "advisory_only": True,
                "anonymous_track_atom_id": atom_id,
                "frame_idx": int(row["frame_idx"]),
                "game": game,
                "identity_component_id": None,
                "identity_eligible": False,
                "identity_status": "unknown",
                "mask_archive": row["mask_archive"],
                "mask_key": row["mask_key"],
                "source_candidate_id": row["source_candidate_id"],
                "source_tracklet_id": int(row["source_tracklet_id"]),
                "visible_bbox_xyxy": row["visible_bbox_xyxy"],
            })
        atoms.append({
            "advisory_only": True,
            "anonymous_local_id": local_id,
            "anonymous_track_atom_id": atom_id,
            "continuity_scope": "owner_reviewed_contiguous_local",
            "first_frame": frames[0],
            "frame_count": len(frames),
            "game": game,
            "identity_component_id": None,
            "identity_eligible": False,
            "identity_status": "unknown",
            "last_frame": frames[-1],
            "source_candidate_id": next(iter(candidates)),
            "source_tracklet_id": next(iter(source_tracks)),
        })
    summary = {
        "anonymous_atoms": len(atoms),
        "events": len({atom["source_candidate_id"] for atom in atoms}),
        "identity_eligible_atoms": 0,
        "observations": len(observations),
    }
    return observations, atoms, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--advisory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise CrowdedAnonymousAtomError(f"output already exists: {args.output}")
        observations, atoms, summary = build(args.advisory.resolve())
        args.output.mkdir(parents=True)
        obs_path = args.output / "anonymous_atom_observations.jsonl"
        atoms_path = args.output / "anonymous_track_atoms.jsonl"
        report_path = args.output / "report.json"
        _write_jsonl(obs_path, observations)
        _write_jsonl(atoms_path, atoms)
        _write_json(report_path, summary)
        _write_json(args.output / "manifest.json", {
            "advisory_only": True,
            "identity_assignment_allowed": False,
            "inputs": {"advisory_manifest": {"path": str(args.advisory / "manifest.json"), "sha256": sha256_file(args.advisory / "manifest.json")}},
            "outputs": {"anonymous_atom_observations.jsonl": sha256_file(obs_path), "anonymous_track_atoms.jsonl": sha256_file(atoms_path), "report.json": sha256_file(report_path)},
            "production_change_allowed": False,
            "schema_version": 1,
            "summary": summary,
            "test10_opened": False,
            "training_allowed": False,
        })
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0
    except (CrowdedAnonymousAtomError, ReadinessError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"crowded anonymous atom build failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
