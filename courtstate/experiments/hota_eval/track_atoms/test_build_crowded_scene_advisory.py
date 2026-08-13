import json
from pathlib import Path

import pytest

from audit_automatic_identity_benchmark_readiness import sha256_file
from build_crowded_scene_advisory import CrowdedSceneAdvisoryError, build


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    atoms = tmp_path / "atoms"
    graph = tmp_path / "graph"
    atoms.mkdir(); graph.mkdir()
    atom_rows = [{"advisory_only": True, "anonymous_local_id": f"event-person-{i}", "anonymous_track_atom_id": f"atom-{i}", "source_candidate_id": "event", "identity_eligible": False} for i in (1, 2)]
    observations = [{"anonymous_track_atom_id": f"atom-{i}"} for i in (1, 2)]
    _write_jsonl(atoms / "anonymous_track_atoms.jsonl", atom_rows)
    _write_jsonl(atoms / "anonymous_atom_observations.jsonl", observations)
    (atoms / "manifest.json").write_text(json.dumps({"advisory_only": True, "identity_assignment_allowed": False, "outputs": {"anonymous_track_atoms.jsonl": sha256_file(atoms / "anonymous_track_atoms.jsonl"), "anonymous_atom_observations.jsonl": sha256_file(atoms / "anonymous_atom_observations.jsonl")}, "production_change_allowed": False, "schema_version": 1, "test10_opened": False, "training_allowed": False}))
    edges = [{"candidate_id": "event", "first_anonymous_local_id": "event-person-1", "second_anonymous_local_id": "event-person-2", "owner_occlusion_order": "first_in_front", "selected_source_frame": 5}]
    _write_jsonl(graph / "occlusion_edges.jsonl", edges)
    (graph / "manifest.json").write_text(json.dumps({"advisory_only": True, "amodal_completion_allowed": False, "evaluation_allowed": False, "identity_inference_allowed": False, "outputs": {"occlusion_edges.jsonl": sha256_file(graph / "occlusion_edges.jsonl")}, "production_change_allowed": False, "schema_version": 1, "test10_opened": False, "training_allowed": False}))
    return atoms, graph


def test_joins_depth_edge_to_anonymous_atoms(tmp_path: Path) -> None:
    atoms, graph = _fixture(tmp_path)
    _, edges, summary = build(atoms, graph)
    assert edges[0]["front_anonymous_track_atom_id"] == "atom-1"
    assert edges[0]["back_anonymous_track_atom_id"] == "atom-2"
    assert edges[0]["usable_for_identity_inference"] is False
    assert summary["directed_depth_edges"] == 1


def test_rejects_cross_event_edge(tmp_path: Path) -> None:
    atoms, graph = _fixture(tmp_path)
    rows = [json.loads((graph / "occlusion_edges.jsonl").read_text())]
    rows[0]["candidate_id"] = "other"
    _write_jsonl(graph / "occlusion_edges.jsonl", rows)
    manifest = json.loads((graph / "manifest.json").read_text())
    manifest["outputs"]["occlusion_edges.jsonl"] = sha256_file(graph / "occlusion_edges.jsonl")
    (graph / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CrowdedSceneAdvisoryError, match="cross-event"):
        build(atoms, graph)
