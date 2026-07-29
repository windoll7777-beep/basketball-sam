from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from resolve_impure_track_review_conflicts import build_conflict_audit


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(root: Path, labels: list[str]) -> tuple[Path, Path, Path]:
    tracklets = root / "tracklets.jsonl"
    tracklets.write_text(
        "".join(
            json.dumps(
                {
                    "tracklet_key": "atom-a",
                    "track_atom_id": "atom-a",
                    "frame_idx": frame,
                    "identity_eligible": False,
                }
            )
            + "\n"
            for frame in range(1, 6)
        ),
        encoding="utf-8",
    )
    tracklets_sha256 = sha256_file(tracklets)

    purity_package = root / "purity-package.json"
    _write_json(
        purity_package,
        {"inputs": {"tracklets": {"sha256": tracklets_sha256}}},
    )
    purity_audit = root / "purity-audit.json"
    _write_json(
        purity_audit,
        {
            "provisional_single_review": True,
            "training_allowed": False,
            "inputs": {
                "package_manifest": {
                    "path": str(purity_package),
                    "sha256": sha256_file(purity_package),
                }
            },
            "tracks": [
                {
                    "tracklet_key": "atom-a",
                    "observation_count": 5,
                    "label": "impure_track",
                    "review_id": "whole-a",
                }
            ],
        },
    )

    adjacent_package = root / "adjacent-package.json"
    _write_json(
        adjacent_package,
        {"inputs": {"tracklets": {"sha256": tracklets_sha256}}},
    )
    adjacent_audit = root / "adjacent-audit.json"
    _write_json(
        adjacent_audit,
        {
            "localization_method": "impure_track_adjacent_boundary_localization",
            "provisional_single_review": True,
            "training_allowed": False,
            "inputs": {
                "package_manifest": {
                    "path": str(adjacent_package),
                    "sha256": sha256_file(adjacent_package),
                }
            },
            "cases": [
                {
                    "review_id": f"pair-{left}",
                    "tracklet_key": "atom-a",
                    "left_anchor": left,
                    "right_anchor": left + 1,
                    "label": label,
                    "source_detector": "exhaustive_adjacent",
                }
                for left, label in zip(range(1, 5), labels)
            ],
        },
    )
    return tracklets, purity_audit, adjacent_audit


def test_all_same_adjacent_chain_stays_unresolved() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _fixture(root, ["same_identity"] * 4)
        first = root / "first"
        second = root / "second"
        report = build_conflict_audit(*inputs, first)
        build_conflict_audit(*inputs, second)
        assert report["summary"] == {
            "impure_tracks": 1,
            "unresolved_distributed_conflicts": 1,
            "boundary_localizable_tracks": 0,
            "boundary_uncertain_tracks": 0,
            "unresolved_observations": 5,
            "dropped_observations": 0,
            "detector_boundary_recall": None,
        }
        unresolved = [
            json.loads(line)
            for line in (first / "unresolved_impure_tracklets.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(unresolved) == 5
        assert all(row["track_atom_id"] is None for row in unresolved)
        assert all(row["tracklet_key"] is None for row in unresolved)
        assert all(row["identity_eligible"] is False for row in unresolved)
        assert all(row["training_allowed"] is False for row in unresolved)
        assert all(
            row["unresolved_reason"] == "whole_impure_all_adjacent_pairs_same"
            for row in unresolved
        )
        for name in (
            "conflict_resolution.json",
            "unresolved_impure_tracklets.jsonl",
            "manifest.json",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()


def test_confirmed_different_pair_is_localizable_not_unresolved() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _fixture(
            root,
            ["same_identity", "different_identity", "same_identity", "same_identity"],
        )
        report = build_conflict_audit(*inputs, root / "output")
        assert report["summary"]["boundary_localizable_tracks"] == 1
        assert report["summary"]["unresolved_distributed_conflicts"] == 0
        assert report["summary"]["unresolved_observations"] == 0


def test_uncertain_pair_stays_boundary_uncertain_not_distributed_conflict() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = _fixture(
            root,
            ["same_identity", "uncertain", "same_identity", "same_identity"],
        )
        report = build_conflict_audit(*inputs, root / "output")
        assert report["summary"]["boundary_uncertain_tracks"] == 1
        assert report["summary"]["unresolved_distributed_conflicts"] == 0
        assert report["summary"]["unresolved_observations"] == 0


def test_incomplete_adjacent_coverage_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, purity_audit, adjacent_audit = _fixture(
            root, ["same_identity"] * 4
        )
        payload = json.loads(adjacent_audit.read_text(encoding="utf-8"))
        payload["cases"].pop()
        _write_json(adjacent_audit, payload)
        try:
            build_conflict_audit(
                tracklets,
                purity_audit,
                adjacent_audit,
                root / "output",
            )
        except ValueError as error:
            assert "adjacent coverage mismatch" in str(error)
        else:
            raise AssertionError("incomplete adjacent coverage was accepted")


if __name__ == "__main__":
    test_all_same_adjacent_chain_stays_unresolved()
    test_confirmed_different_pair_is_localizable_not_unresolved()
    test_uncertain_pair_stays_boundary_uncertain_not_distributed_conflict()
    test_incomplete_adjacent_coverage_fails_closed()
    print("OK: 4 impure-track review-conflict tests passed")
