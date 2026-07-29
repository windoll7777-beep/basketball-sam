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


def test_impure_atom_emits_every_adjacent_observation_pair() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, source_manifest, audit = write_fixture(root)
        report = build_selection(
            tracklets, source_manifest, audit, root / "selection.json"
        )
        assert report["summary"] == {
            "impure_tracks": 1,
            "selected_adjacent_pairs": 2,
            "tracks_with_adjacent_pairs": 1,
            "unresolved_impure_tracks": 0,
        }
        assert report["impure_track_keys"] == ["impure"]
        assert len(report["events"]) == 2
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
    test_selection_is_deterministic_and_checksum_bound()
    print("OK: 2 exhaustive adjacent-boundary selection tests passed")
