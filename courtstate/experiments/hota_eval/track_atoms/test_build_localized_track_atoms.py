from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_localized_track_atoms import build_atoms, split_cases, split_track


def localization_report() -> dict:
    return {
        "provisional_single_review": True,
        "cases": [
            {
                "review_id": "a",
                "tracklet_key": "0:1",
                "event_kind": "contiguous_boundary",
                "left_anchor": 3,
                "right_anchor": 6,
                "label": "different_identity",
            },
            {
                "review_id": "b",
                "tracklet_key": "0:2",
                "event_kind": "contiguous_boundary",
                "left_anchor": 4,
                "right_anchor": 7,
                "label": "uncertain",
            },
            {
                "review_id": "ignored",
                "tracklet_key": "0:3",
                "event_kind": "gap_boundary",
                "left_anchor": 4,
                "right_anchor": 7,
                "label": "same_identity",
            },
        ],
    }


def test_different_and_uncertain_split_but_same_does_not() -> None:
    grouped = split_cases(localization_report())
    assert sorted(grouped) == ["0:1", "0:2"]
    assert grouped["0:1"][0]["label"] == "different_identity"
    assert grouped["0:2"][0]["label"] == "uncertain"


def test_split_track_keeps_protection_band_unknown() -> None:
    rows = [{"frame_idx": frame} for frame in range(1, 9)]
    boundaries = [
        {
            "review_id": "a",
            "label": "different_identity",
            "left_anchor": 3,
            "right_anchor": 6,
            "event_kind": "contiguous_boundary",
        }
    ]
    atoms, transitions = split_track("0:1", rows, boundaries)
    assert [[row["frame_idx"] for row in atom] for atom in atoms] == [
        [1, 2, 3],
        [6, 7, 8],
    ]
    assert [row["frame_idx"] for row in transitions] == [4, 5]
    assert all(row["track_atom_id"] is None for row in transitions)
    assert all(row["identity_eligible"] is False for row in transitions)


def test_build_is_deterministic_and_identity_safe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets = root / "tracklets.jsonl"
        tracklets.write_text(
            "".join(
                json.dumps(
                    {
                        "shot_id": 0,
                        "tracklet_id": tracklet,
                        "frame_idx": frame,
                        "x1": 1,
                        "y1": 2,
                        "x2": 10,
                        "y2": 20,
                    }
                )
                + "\n"
                for tracklet in (1, 2)
                for frame in range(1, 9)
            ),
            encoding="utf-8",
        )
        localization = root / "localization.json"
        localization.write_text(
            json.dumps(localization_report()), encoding="utf-8"
        )
        first, second = root / "first", root / "second"
        first_manifest = build_atoms(tracklets, localization, first, 1, 8)
        second_manifest = build_atoms(tracklets, localization, second, 1, 8)
        assert first_manifest["summary"] == {
            "source_tracks": 2,
            "split_boundaries": 2,
            "derived_atoms": 4,
            "purity_review_eligible_atoms": 4,
            "derived_observations": 12,
            "unknown_transition_observations": 4,
        }
        for name in (
            "localized_atom_tracklets.jsonl",
            "unknown_transitions.jsonl",
            "manifest.json",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()
        derived = [
            json.loads(line)
            for line in (first / "localized_atom_tracklets.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert all(row["identity_eligible"] is False for row in derived)
        assert all(row["tracklet_key"].startswith("localized-atom-") for row in derived)


if __name__ == "__main__":
    test_different_and_uncertain_split_but_same_does_not()
    test_split_track_keeps_protection_band_unknown()
    test_build_is_deterministic_and_identity_safe()
    print("OK: 3 localized track-atom builder tests passed")
