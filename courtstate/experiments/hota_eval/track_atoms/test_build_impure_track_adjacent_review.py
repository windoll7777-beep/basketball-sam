from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_impure_track_adjacent_review import build_selection
from detect_track_atom_boundaries import sha256_file


def write_fixture(root: Path) -> tuple[Path, Path, Path]:
    tracklets = root / "atoms.jsonl"
    rows = [
        {"tracklet_key": "impure", "frame_idx": frame, "x1": 1, "y1": 2, "x2": 3, "y2": 4}
        for frame in (1, 2, 4)
    ] + [
        {
            "tracklet_key": "impure-other",
            "frame_idx": frame,
            "x1": 1,
            "y1": 2,
            "x2": 3,
            "y2": 4,
        }
        for frame in (10, 11)
    ] + [
        {"tracklet_key": "pure", "frame_idx": frame, "x1": 1, "y1": 2, "x2": 3, "y2": 4}
        for frame in (7, 8)
    ]
    tracklets.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    source_manifest = root / "source-manifest.json"
    source_manifest.write_text(
        json.dumps(
            {
                "identity_eligible": False,
                "training_allowed": False,
                "outputs": {"atoms.jsonl": sha256_file(tracklets)},
            }
        ),
        encoding="utf-8",
    )
    review_manifest = root / "review-manifest.json"
    review_manifest.write_text(
        json.dumps(
            {
                "binding_sha256": "fixture-binding",
                "inputs": {"tracklets": {"sha256": sha256_file(tracklets)}},
            }
        ),
        encoding="utf-8",
    )
    audit = root / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "provisional_single_review": True,
                "training_allowed": False,
                "inputs": {
                    "package_manifest": {
                        "path": str(review_manifest),
                        "sha256": sha256_file(review_manifest),
                    },
                    "decisions": {"sha256": "owner-submission"},
                },
                "tracks": [
                    {
                        "tracklet_key": "impure-other",
                        "observation_count": 2,
                        "label": "impure_track",
                    },
                    {
                        "tracklet_key": "impure",
                        "observation_count": 3,
                        "label": "impure_track",
                    },
                    {
                        "tracklet_key": "pure",
                        "observation_count": 2,
                        "label": "pure_track",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return tracklets, source_manifest, audit


def write_unresolved_manifest(
    root: Path,
    tracklets: Path,
    source_manifest: Path,
    audit: Path,
) -> Path:
    unresolved = root / "unresolved_impure_atoms.jsonl"
    unresolved.write_text(
        json.dumps(
            {
                "first_frame": 1,
                "last_frame": 4,
                "observation_count": 3,
                "parent_track_atom_id": "impure",
                "reason": "too_short_for_lossless_bisection",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = root / "bisection-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "advisory_only": True,
                "identity_eligible": False,
                "training_allowed": False,
                "summary": {
                    "impure_atoms": 2,
                    "bisected_impure_atoms": 1,
                    "unresolved_short_impure_atoms": 1,
                    "dropped_observations": 0,
                },
                "parents": [
                    {"parent_track_atom_id": "impure-other"},
                ],
                "inputs": {
                    "tracklets": {"sha256": sha256_file(tracklets)},
                    "source_manifest": {"sha256": sha256_file(source_manifest)},
                    "purity_audit": {"sha256": sha256_file(audit)},
                },
                "outputs": {
                    "unresolved_impure_atoms.jsonl": sha256_file(unresolved),
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return manifest


def test_impure_atom_emits_every_adjacent_observation_pair() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, source_manifest, audit = write_fixture(root)
        report = build_selection(
            tracklets, source_manifest, audit, root / "selection.json"
        )
        assert report["summary"] == {
            "impure_tracks": 2,
            "selected_adjacent_pairs": 3,
            "tracks_with_adjacent_pairs": 2,
            "unresolved_impure_tracks": 0,
        }
        assert report["impure_track_keys"] == ["impure", "impure-other"]
        assert len(report["events"]) == 3
        assert report["events"][0]["split_after_frame"] == 1
        assert report["events"][0]["right_stable_frame"] == 2
        assert report["events"][1]["left_frame"] == 2
        assert report["events"][1]["right_frame"] == 4
        assert all(
            event["source_detector"] == "exhaustive_adjacent"
            for event in report["events"]
        )
        assert all(event["boundary_pair"] is True for event in report["events"])
        assert all("boundary_candidate" not in event for event in report["events"])


def test_unresolved_manifest_selects_only_terminal_impure_scope() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, source_manifest, audit = write_fixture(root)
        bisection_manifest = write_unresolved_manifest(
            root, tracklets, source_manifest, audit
        )
        report = build_selection(
            tracklets,
            source_manifest,
            audit,
            root / "selection.json",
            bisection_manifest,
        )
        assert report["terminal_unresolved_scope"] is True
        assert report["impure_track_keys"] == ["impure"]
        assert report["summary"] == {
            "impure_tracks": 1,
            "selected_adjacent_pairs": 2,
            "tracks_with_adjacent_pairs": 1,
            "unresolved_impure_tracks": 0,
        }
        assert {event["tracklet_key"] for event in report["events"]} == {"impure"}
        assert report["inputs"]["unresolved_bisection_manifest"]["sha256"] == (
            sha256_file(bisection_manifest)
        )
        assert report["inputs"]["unresolved_impure_atoms"]["sha256"] == sha256_file(
            root / "unresolved_impure_atoms.jsonl"
        )


def test_unresolved_scope_rejects_tampered_ledger_and_incomplete_coverage() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, source_manifest, audit = write_fixture(root)
        bisection_manifest = write_unresolved_manifest(
            root, tracklets, source_manifest, audit
        )
        unresolved = root / "unresolved_impure_atoms.jsonl"
        unresolved.write_text(
            unresolved.read_text(encoding="utf-8").replace(
                '"observation_count": 3', '"observation_count": 2'
            ),
            encoding="utf-8",
        )
        try:
            build_selection(
                tracklets,
                source_manifest,
                audit,
                root / "tampered.json",
                bisection_manifest,
            )
        except ValueError as exc:
            assert "ledger checksum mismatch" in str(exc)
        else:
            raise AssertionError("tampered unresolved ledger must fail closed")

        payload = json.loads(bisection_manifest.read_text(encoding="utf-8"))
        payload["outputs"]["unresolved_impure_atoms.jsonl"] = sha256_file(unresolved)
        bisection_manifest.write_text(json.dumps(payload), encoding="utf-8")
        try:
            build_selection(
                tracklets,
                source_manifest,
                audit,
                root / "forged-metadata.json",
                bisection_manifest,
            )
        except ValueError as exc:
            assert "metadata mismatch" in str(exc)
        else:
            raise AssertionError("forged unresolved metadata must fail closed")

        bisection_manifest = write_unresolved_manifest(
            root, tracklets, source_manifest, audit
        )
        payload = json.loads(bisection_manifest.read_text(encoding="utf-8"))
        payload["parents"] = []
        payload["summary"]["bisected_impure_atoms"] = 0
        bisection_manifest.write_text(json.dumps(payload), encoding="utf-8")
        try:
            build_selection(
                tracklets,
                source_manifest,
                audit,
                root / "incomplete.json",
                bisection_manifest,
            )
        except ValueError as exc:
            assert "impure coverage mismatch" in str(exc)
        else:
            raise AssertionError("incomplete unresolved coverage must fail closed")


def test_selection_is_deterministic_and_checksum_bound() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, source_manifest, audit = write_fixture(root)
        first, second = root / "first.json", root / "second.json"
        build_selection(tracklets, source_manifest, audit, first)
        build_selection(tracklets, source_manifest, audit, second)
        assert first.read_bytes() == second.read_bytes()
        payload = json.loads(first.read_text(encoding="utf-8"))
        assert payload["inputs"]["tracklets"]["sha256"] == sha256_file(tracklets)
        assert payload["inputs"]["purity_audit"]["sha256"] == sha256_file(audit)


if __name__ == "__main__":
    test_impure_atom_emits_every_adjacent_observation_pair()
    test_unresolved_manifest_selects_only_terminal_impure_scope()
    test_unresolved_scope_rejects_tampered_ledger_and_incomplete_coverage()
    test_selection_is_deterministic_and_checksum_bound()
    print("OK: 4 exhaustive adjacent-boundary selection tests passed")
