import json
from pathlib import Path

import pytest

from audit_automatic_identity_benchmark_readiness import sha256_file
from build_crowded_anonymous_track_atoms import CrowdedAnonymousAtomError, build


def _fixture(tmp_path: Path, frames: tuple[int, ...] = (4, 5)) -> Path:
    package = tmp_path / "advisory"
    package.mkdir()
    rows = []
    for frame in frames:
        rows.append({
            "advisory_only": True,
            "anonymous_local_id": "event-person-1",
            "frame_idx": frame,
            "game": "test3",
            "identity_id": None,
            "identity_status": "unknown",
            "mask_archive": "/seed/event.npz",
            "mask_key": f"f{frame}_mask1",
            "production_change_allowed": False,
            "source_candidate_id": "event",
            "source_tracklet_id": 9,
            "visible_bbox_xyxy": [1, 2, 8, 9],
        })
    rows_path = package / "crowded_instances_advisory.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (package / "manifest.json").write_text(json.dumps({
        "advisory_only": True,
        "evaluation_allowed": False,
        "identity_assignment_allowed": False,
        "instance_gold": False,
        "outputs": {"crowded_instances_advisory.jsonl": sha256_file(rows_path)},
        "production_change_allowed": False,
        "schema_version": 1,
        "test10_opened": False,
        "training_allowed": False,
    }))
    return package


def test_builds_contiguous_identity_unknown_atom(tmp_path: Path) -> None:
    observations, atoms, summary = build(_fixture(tmp_path))
    assert len(observations) == 2
    assert atoms[0]["frame_count"] == 2
    assert atoms[0]["anonymous_local_id"] == "event-person-1"
    assert atoms[0]["identity_status"] == "unknown"
    assert atoms[0]["identity_component_id"] is None
    assert summary == {"anonymous_atoms": 1, "events": 1, "identity_eligible_atoms": 0, "observations": 2}


def test_rejects_non_contiguous_atom(tmp_path: Path) -> None:
    with pytest.raises(CrowdedAnonymousAtomError, match="not frame-contiguous"):
        build(_fixture(tmp_path, (4, 6)))


def test_rejects_identity_assignment_enabled(tmp_path: Path) -> None:
    package = _fixture(tmp_path)
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["identity_assignment_allowed"] = True
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CrowdedAnonymousAtomError, match="safety"):
        build(package)
