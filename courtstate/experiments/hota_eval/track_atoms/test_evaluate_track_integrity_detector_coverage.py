from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from evaluate_blind_candidate_review import write_json
from evaluate_track_integrity_detector_coverage import build_audit


def prepare(root: Path) -> tuple[Path, Path, Path]:
    tracklets_hash = "frozen-tracklets-sha256"
    package_manifest = root / "package-manifest.json"
    write_json(
        package_manifest,
        {
            "binding_sha256": "binding-v1",
            "inputs": {"tracklets": {"sha256": tracklets_hash}},
        },
    )
    result = root / "integrity-result"
    result.mkdir()
    submitted = result / "submitted_decisions.jsonl"
    submitted.write_text('{"review_id":"review-1"}\n', encoding="utf-8")
    tracks = [
        {"tracklet_key": "0:1", "label": "pure_track"},
        {"tracklet_key": "0:2", "label": "impure_track"},
        {"tracklet_key": "0:3", "label": "uncertain"},
        {"tracklet_key": "0:4", "label": "impure_track"},
    ]
    summary = {
        "reviewed_raw_tracks": 4,
        "eligible_raw_tracks": 3,
        "pure_tracks": 1,
        "impure_tracks": 2,
        "uncertain_tracks": 1,
    }
    audit_path = result / "track_integrity_audit.json"
    write_json(
        audit_path,
        {
            "provisional_single_review": True,
            "gold_eligible": False,
            "production_change_allowed": False,
            "training_allowed": False,
            "summary": summary,
            "tracks": tracks,
            "inputs": {
                "decisions": {"sha256": sha256_file(submitted)},
                "package_manifest": {
                    "path": str(package_manifest),
                    "sha256": sha256_file(package_manifest),
                },
            },
        },
    )
    write_json(
        result / "manifest.json",
        {
            "source_binding_sha256": "binding-v1",
            "summary": summary,
            "outputs": {
                "submitted_decisions.jsonl": sha256_file(submitted),
                "track_integrity_audit.json": sha256_file(audit_path),
            },
        },
    )
    gap = root / "gap.json"
    write_json(
        gap,
        {
            "inputs": {"tracklets": {"sha256": tracklets_hash}},
            "summary": {"gap_events": 2, "boundary_candidates": 1},
            "events": [
                {
                    "tracklet_key": "0:1",
                    "left_frame": 3,
                    "right_frame": 5,
                    "boundary_candidate": True,
                    "score": 0.7,
                },
                {
                    "tracklet_key": "0:1",
                    "left_frame": 5,
                    "right_frame": 7,
                    "boundary_candidate": False,
                    "score": 0.2,
                },
            ],
        },
    )
    continuous = root / "continuous.json"
    write_json(
        continuous,
        {
            "inputs": {"tracklets": {"sha256": tracklets_hash}},
            "summary": {"boundary_candidates_after_suppression": 3},
            "candidates": [
                {
                    "tracklet_key": tracklet,
                    "split_after_frame": frame,
                    "boundary_candidate": True,
                    "score": score,
                }
                for tracklet, frame, score in (
                    ("0:2", 10, 0.8),
                    ("0:3", 20, 0.6),
                    ("0:9", 30, 0.9),
                )
            ],
        },
    )
    return result, gap, continuous


def test_track_level_labels_never_become_boundary_metrics() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        integrity, gap, continuous = prepare(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_audit(integrity, gap, continuous, first)
        second_manifest = build_audit(integrity, gap, continuous, second)
        assert first_manifest == second_manifest
        assert first_manifest["source_binding_sha256"] == "binding-v1"
        for name in ("manifest.json", "track_integrity_detector_coverage.json"):
            assert (first / name).read_bytes() == (second / name).read_bytes()
        report = json.loads(
            (first / "track_integrity_detector_coverage.json").read_text(
                encoding="utf-8"
            )
        )
        summary = report["overall"]
        assert summary["detector_candidates"] == 4
        assert summary["provisional_false_positive"] == 1
        assert summary["requires_boundary_localization"] == 1
        assert summary["excluded_uncertain_track"] == 1
        assert summary["excluded_unreviewed_track"] == 1
        assert summary["candidate_precision"] is None
        assert summary["detector_boundary_recall"] is None
        assert summary["impure_track_candidate_coverage"] == 0.5
        assert report["unresolved_impure_track_keys"] == ["0:4"]
        assert report["gap"]["events"][0]["outcome"] == (
            "provisional_false_positive"
        )


def test_prediction_tracklets_mismatch_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        integrity, gap, continuous = prepare(root)
        payload = json.loads(continuous.read_text(encoding="utf-8"))
        payload["inputs"]["tracklets"]["sha256"] = "wrong"
        write_json(continuous, payload)
        try:
            build_audit(integrity, gap, continuous, root / "output")
        except ValueError as error:
            assert "tracklets checksums do not match" in str(error)
        else:
            raise AssertionError("mismatched prediction tracklets were accepted")


def test_changed_integrity_artifact_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        integrity, gap, continuous = prepare(root)
        audit_path = integrity / "track_integrity_audit.json"
        audit_path.write_text(
            audit_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
        )
        try:
            build_audit(integrity, gap, continuous, root / "output")
        except ValueError as error:
            assert "integrity result checksum mismatch" in str(error)
        else:
            raise AssertionError("changed integrity artifact was accepted")


def test_integrity_summary_mismatch_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        integrity, gap, continuous = prepare(root)
        audit_path = integrity / "track_integrity_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        audit["summary"]["pure_tracks"] = 2
        write_json(audit_path, audit)
        result_manifest = json.loads(
            (integrity / "manifest.json").read_text(encoding="utf-8")
        )
        result_manifest["summary"] = audit["summary"]
        result_manifest["outputs"]["track_integrity_audit.json"] = sha256_file(
            audit_path
        )
        write_json(integrity / "manifest.json", result_manifest)
        try:
            build_audit(integrity, gap, continuous, root / "output")
        except ValueError as error:
            assert "integrity summary mismatch" in str(error)
        else:
            raise AssertionError("invalid integrity summary was accepted")


if __name__ == "__main__":
    test_track_level_labels_never_become_boundary_metrics()
    test_prediction_tracklets_mismatch_fails_closed()
    test_changed_integrity_artifact_fails_closed()
    test_integrity_summary_mismatch_fails_closed()
    print("OK: 4 track-integrity detector-coverage tests passed")
