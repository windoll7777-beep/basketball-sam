from __future__ import annotations

import json
import tempfile
from pathlib import Path

from bisect_unresolved_impure_raw_tracks import build_initial_bisection
from build_track_atom_lineage_followup import _root_leaves
from detect_track_atom_boundaries import sha256_file
from evaluate_blind_candidate_review import write_json


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def prepare(root: Path) -> tuple[Path, Path, Path]:
    rows = []
    specs = ((1, 4), (2, 6), (3, 3), (4, 4), (5, 1))
    for tracklet_id, count in specs:
        for frame_idx in range(count):
            rows.append(
                {
                    "shot_id": 0,
                    "tracklet_id": tracklet_id,
                    "frame_idx": frame_idx,
                    "x1": 10,
                    "y1": 20,
                    "x2": 30,
                    "y2": 60,
                    "team": "A",
                    "gid": tracklet_id,
                }
            )
    tracklets = root / "tracklets.jsonl"
    write_jsonl(tracklets, rows)

    package = root / "review-package"
    package.mkdir()
    package_manifest = package / "manifest.json"
    write_json(
        package_manifest,
        {
            "binding_sha256": "binding-v1",
            "frame_window": {"start": 0, "end": 5},
            "min_observations": 2,
            "raw_tracks_in_window": 5,
            "review_cases": 4,
            "excluded_short_tracks": 1,
            "inputs": {
                "tracklets": {
                    "path": str(tracklets),
                    "sha256": sha256_file(tracklets),
                }
            },
        },
    )

    result = root / "integrity-result"
    result.mkdir()
    submitted = result / "submitted_decisions.jsonl"
    submitted.write_text('{"review_id":"owner"}\n', encoding="utf-8")
    tracks = [
        {
            "tracklet_key": f"0:{tracklet_id}",
            "label": label,
            "observation_count": count,
            "gap_count": 0,
        }
        for tracklet_id, count, label in (
            (1, 4, "pure_track"),
            (2, 6, "impure_track"),
            (3, 3, "impure_track"),
            (4, 4, "uncertain"),
        )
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
    continuous = root / "continuous.json"
    write_json(gap, {"events": []})
    write_json(continuous, {"candidates": []})
    selection = root / "selection.json"
    write_json(
        selection,
        {
            "label_informed_selection": True,
            "held_out_evaluation": False,
            "review_mode": "impure_track_candidate_boundary_localization",
            "summary": {
                "impure_tracks": 2,
                "selected_candidates": 0,
                "tracks_with_candidates": 0,
                "unresolved_impure_tracks": 2,
            },
            "impure_track_keys": ["0:2", "0:3"],
            "unresolved_impure_track_keys": ["0:2", "0:3"],
            "events": [],
            "inputs": {
                "integrity_report": {
                    "path": str(audit_path),
                    "sha256": sha256_file(audit_path),
                },
                "gap_predictions": {"path": str(gap), "sha256": sha256_file(gap)},
                "continuous_predictions": {
                    "path": str(continuous),
                    "sha256": sha256_file(continuous),
                },
            },
        },
    )
    return tracklets, result, selection


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_initial_bisection_is_lossless_anonymous_and_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, result, selection = prepare(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_initial_bisection(tracklets, result, selection, first)
        second_manifest = build_initial_bisection(tracklets, result, selection, second)
        assert first_manifest == second_manifest
        for name in (
            "manifest.json",
            "unresolved_impure_root_atoms.jsonl",
            "purity_bisection_tracklets.jsonl",
            "unresolved_short_impure_tracklets.jsonl",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()

        summary = first_manifest["summary"]
        assert first_manifest["gold_eligible"] is False
        assert first_manifest["production_change_allowed"] is False
        assert summary == {
            "reviewed_raw_tracks": 4,
            "unreviewed_short_raw_tracks": 1,
            "impure_raw_tracks": 2,
            "candidate_covered_impure_tracks": 0,
            "target_unresolved_impure_tracks": 2,
            "root_atoms": 2,
            "root_observations": 9,
            "bisected_impure_atoms": 1,
            "unresolved_short_impure_atoms": 1,
            "child_atoms": 2,
            "child_observations": 6,
            "unresolved_short_observations": 3,
            "dropped_observations": 0,
            "detector_boundary_recall": None,
        }
        roots = load_jsonl(first / "unresolved_impure_root_atoms.jsonl")
        children = load_jsonl(first / "purity_bisection_tracklets.jsonl")
        unresolved = load_jsonl(first / "unresolved_short_impure_tracklets.jsonl")
        assert len(roots) == 9
        assert len(children) == 6
        assert len(unresolved) == 3
        assert all("team" not in row and row["source_team"] == "A" for row in roots)
        assert all("gid" not in row and "source_gid" in row for row in roots)
        assert all(row["identity_eligible"] is False for row in children)
        assert all(row["training_allowed"] is False for row in children)
        assert all(row["tracklet_key"] is None for row in unresolved)
        assert all(row["track_atom_id"] is None for row in unresolved)
        assert all(
            row["identity_assignment_status"] == "unknown_transition"
            for row in unresolved
        )
        leaves = _root_leaves(first_manifest, [first_manifest])
        assert len(leaves) == 3
        assert sum(
            leaf["root_track_atom_id"] != leaf["track_atom_id"]
            for leaf in leaves.values()
        ) == 2


def test_selection_scope_mismatch_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, result, selection = prepare(root)
        payload = json.loads(selection.read_text())
        payload["unresolved_impure_track_keys"] = ["0:2"]
        payload["summary"]["unresolved_impure_tracks"] = 1
        write_json(selection, payload)
        try:
            build_initial_bisection(tracklets, result, selection, root / "output")
        except ValueError as error:
            assert "does not cover every impure track" in str(error)
        else:
            raise AssertionError("incomplete unresolved impure scope was accepted")


def test_changed_selection_input_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, result, selection = prepare(root)
        payload = json.loads(selection.read_text())
        gap_path = Path(payload["inputs"]["gap_predictions"]["path"])
        gap_path.write_text(gap_path.read_text() + "\n", encoding="utf-8")
        try:
            build_initial_bisection(tracklets, result, selection, root / "output")
        except ValueError as error:
            assert "gap predictions checksum mismatch" in str(error)
        else:
            raise AssertionError("changed selection input was accepted")


def test_changed_raw_tracklets_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, result, selection = prepare(root)
        tracklets.write_text(tracklets.read_text() + "\n", encoding="utf-8")
        try:
            build_initial_bisection(tracklets, result, selection, root / "output")
        except ValueError as error:
            assert "raw tracklets do not match" in str(error)
        else:
            raise AssertionError("changed raw tracklets were accepted")


def test_empty_unresolved_scope_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, result, selection = prepare(root)
        payload = json.loads(selection.read_text())
        payload["events"] = [
            {"tracklet_key": key, "boundary_candidate": True}
            for key in ("0:2", "0:3")
        ]
        payload["unresolved_impure_track_keys"] = []
        payload["summary"].update(
            {
                "selected_candidates": 2,
                "tracks_with_candidates": 2,
                "unresolved_impure_tracks": 0,
            }
        )
        write_json(selection, payload)
        try:
            build_initial_bisection(tracklets, result, selection, root / "output")
        except ValueError as error:
            assert "no unresolved impure tracks" in str(error)
        else:
            raise AssertionError("empty unresolved scope produced a bisection")


if __name__ == "__main__":
    test_initial_bisection_is_lossless_anonymous_and_deterministic()
    test_selection_scope_mismatch_fails_closed()
    test_changed_selection_input_fails_closed()
    test_changed_raw_tracklets_fail_closed()
    test_empty_unresolved_scope_fails_closed()
    print("OK: 5 unresolved-impure initial-bisection tests passed")
