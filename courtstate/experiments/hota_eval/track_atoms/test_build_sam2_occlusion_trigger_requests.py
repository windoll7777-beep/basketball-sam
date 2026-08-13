import json
from pathlib import Path

import pytest

from audit_automatic_identity_benchmark_readiness import sha256_file
from build_sam2_occlusion_trigger_requests import Sam2OcclusionTriggerError, build


def _package(tmp_path: Path, rows: list[dict]) -> tuple[Path, Path]:
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "advisory_only": True,
        "outputs": {"candidates.jsonl": sha256_file(candidates)},
        "production_change_allowed": False,
        "schema_version": 1,
        "test10_opened": False,
        "training_allowed": False,
    }))
    return candidates, manifest


def test_repeated_multi_person_event_builds_bounded_unknown_request(tmp_path: Path) -> None:
    candidates, manifest = _package(tmp_path, [{
        "candidate_id": "event-1", "frame_idx": 12, "frames_with_two_plus": 3,
        "game": "game-a", "production_bbox": [1, 2, 11, 22],
    }])
    requests, summary = build(candidates, manifest)
    assert summary["requests"] == 1
    assert requests[0]["identity_status"] == "unknown"
    assert requests[0]["identity_assignment_allowed"] is False
    assert requests[0]["frames_before"] == 10 and requests[0]["frames_after"] == 20
    assert requests[0]["pose_evidence_policy"] == "advisory_only_never_terminate_sam2_alone"


def test_weak_event_is_not_sent_to_sam2(tmp_path: Path) -> None:
    candidates, manifest = _package(tmp_path, [{
        "candidate_id": "event-1", "frame_idx": 12, "frames_with_two_plus": 2,
        "game": "game-a", "production_bbox": [1, 2, 11, 22],
    }])
    assert build(candidates, manifest)[0] == []


def test_tampered_candidates_fail_closed(tmp_path: Path) -> None:
    candidates, manifest = _package(tmp_path, [])
    candidates.write_text("{}\n")
    with pytest.raises(Sam2OcclusionTriggerError, match="checksum"):
        build(candidates, manifest)
