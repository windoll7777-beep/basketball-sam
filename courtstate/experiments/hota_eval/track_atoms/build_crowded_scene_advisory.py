"""Join anonymous crowded atoms and occlusion edges into a safe scene sidecar."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, sha256_file


class CrowdedSceneAdvisoryError(ReadinessError):
    """Crowded atom or occlusion graph inputs are unsafe or inconsistent."""


def _safe_manifest(path: Path, *, graph: bool) -> dict:
    manifest = _read_json(path / "manifest.json", "crowded scene input manifest")
    required_false = ["production_change_allowed", "training_allowed", "test10_opened"]
    if graph:
        required_false += ["identity_inference_allowed", "amodal_completion_allowed", "evaluation_allowed"]
    else:
        required_false += ["identity_assignment_allowed"]
    if manifest.get("schema_version") != 1 or manifest.get("advisory_only") is not True or any(manifest.get(key) is not False for key in required_false):
        raise CrowdedSceneAdvisoryError("crowded scene input safety mismatch")
    return manifest


def build(atoms_dir: Path, graph_dir: Path) -> tuple[list[dict], list[dict], dict]:
    _reject_test10(atoms_dir, "crowded anonymous atoms")
    _reject_test10(graph_dir, "crowded occlusion graph")
    atoms_manifest = _safe_manifest(atoms_dir, graph=False)
    graph_manifest = _safe_manifest(graph_dir, graph=True)
    atoms_path = atoms_dir / "anonymous_track_atoms.jsonl"
    observations_path = atoms_dir / "anonymous_atom_observations.jsonl"
    edges_path = graph_dir / "occlusion_edges.jsonl"
    if atoms_manifest.get("outputs", {}).get("anonymous_track_atoms.jsonl") != sha256_file(atoms_path) or atoms_manifest.get("outputs", {}).get("anonymous_atom_observations.jsonl") != sha256_file(observations_path) or graph_manifest.get("outputs", {}).get("occlusion_edges.jsonl") != sha256_file(edges_path):
        raise CrowdedSceneAdvisoryError("crowded scene input checksum mismatch")
    atoms = _read_jsonl(atoms_path, "crowded anonymous atoms")
    observations = _read_jsonl(observations_path, "crowded anonymous observations")
    edges = _read_jsonl(edges_path, "crowded occlusion edges")
    by_local = {str(row.get("anonymous_local_id")): row for row in atoms}
    if len(by_local) != len(atoms) or "None" in by_local:
        raise CrowdedSceneAdvisoryError("anonymous local ID mismatch")
    atom_ids = {row["anonymous_track_atom_id"] for row in atoms}
    if any(row.get("anonymous_track_atom_id") not in atom_ids for row in observations):
        raise CrowdedSceneAdvisoryError("observation references unknown atom")
    joined_edges = []
    for edge in edges:
        first = by_local.get(str(edge.get("first_anonymous_local_id")))
        second = by_local.get(str(edge.get("second_anonymous_local_id")))
        if first is None or second is None or first["source_candidate_id"] != edge.get("candidate_id") or second["source_candidate_id"] != edge.get("candidate_id"):
            raise CrowdedSceneAdvisoryError("occlusion edge references unknown or cross-event atom")
        label = edge.get("owner_occlusion_order")
        directed = label in {"first_in_front", "second_in_front"}
        joined_edges.append({
            "advisory_only": True,
            "back_anonymous_track_atom_id": second["anonymous_track_atom_id"] if label == "first_in_front" else first["anonymous_track_atom_id"] if label == "second_in_front" else None,
            "candidate_id": edge["candidate_id"],
            "first_anonymous_track_atom_id": first["anonymous_track_atom_id"],
            "front_anonymous_track_atom_id": first["anonymous_track_atom_id"] if label == "first_in_front" else second["anonymous_track_atom_id"] if label == "second_in_front" else None,
            "occlusion_order": label,
            "second_anonymous_track_atom_id": second["anonymous_track_atom_id"],
            "selected_source_frame": int(edge["selected_source_frame"]),
            "usable_as_depth_order": directed,
            "usable_for_amodal_completion": False,
            "usable_for_identity_inference": False,
        })
    summary = {"anonymous_atoms": len(atoms), "observations": len(observations), "occlusion_pairs": len(joined_edges), "directed_depth_edges": sum(row["usable_as_depth_order"] for row in joined_edges), "identity_eligible_atoms": 0}
    return atoms, joined_edges, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", required=True, type=Path)
    parser.add_argument("--occlusion-graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise CrowdedSceneAdvisoryError(f"output already exists: {args.output}")
        atoms, edges, summary = build(args.atoms.resolve(), args.occlusion_graph.resolve())
        args.output.mkdir(parents=True)
        atom_path = args.output / "anonymous_track_atoms.jsonl"
        edge_path = args.output / "occlusion_edges.jsonl"
        report_path = args.output / "report.json"
        atom_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in atoms))
        edge_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in edges))
        report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        manifest = {"advisory_only": True, "amodal_completion_allowed": False, "identity_assignment_allowed": False, "inputs": {"atoms_manifest": {"path": str(args.atoms / "manifest.json"), "sha256": sha256_file(args.atoms / "manifest.json")}, "occlusion_graph_manifest": {"path": str(args.occlusion_graph / "manifest.json"), "sha256": sha256_file(args.occlusion_graph / "manifest.json")}}, "outputs": {"anonymous_track_atoms.jsonl": sha256_file(atom_path), "occlusion_edges.jsonl": sha256_file(edge_path), "report.json": sha256_file(report_path)}, "production_change_allowed": False, "schema_version": 1, "summary": summary, "test10_opened": False, "training_allowed": False}
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (CrowdedSceneAdvisoryError, ReadinessError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"crowded scene advisory build failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
