from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_track_atom_lineage_followup import build_selection
from detect_track_atom_boundaries import sha256_file


def test_lineage_followup_closes_leaf_joins_and_bridges_uncertain_center() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets = root / "root.jsonl"
        tracklets.write_text(
            "".join(
                json.dumps({"tracklet_key": "root-a", "frame_idx": frame}) + "\n"
                for frame in range(1, 9)
            ),
            encoding="utf-8",
        )
        root_manifest = root / "root-manifest.json"
        root_manifest.write_text(
            json.dumps(
                {
                    "atoms": [
                        {
                            "track_atom_id": "root-a",
                            "observation_count": 8,
                            "first_frame": 1,
                            "last_frame": 8,
                        }
                    ],
                    "outputs": {"root.jsonl": sha256_file(tracklets)},
                }
            ),
            encoding="utf-8",
        )
        first_bisection = root / "b1.json"
        first_bisection.write_text(
            json.dumps(
                {
                    "identity_eligible": False,
                    "training_allowed": False,
                    "parents": [
                        {
                            "parent_track_atom_id": "root-a",
                            "children": [
                                {
                                    "track_atom_id": "leaf-left",
                                    "observation_count": 3,
                                    "first_frame": 1,
                                    "last_frame": 3,
                                },
                                {
                                    "track_atom_id": "leaf-right",
                                    "observation_count": 5,
                                    "first_frame": 4,
                                    "last_frame": 8,
                                },
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        second_bisection = root / "b2.json"
        second_bisection.write_text(
            json.dumps(
                {
                    "identity_eligible": False,
                    "training_allowed": False,
                    "parents": [
                        {
                            "parent_track_atom_id": "leaf-right",
                            "children": [
                                {
                                    "track_atom_id": "leaf-middle",
                                    "observation_count": 3,
                                    "first_frame": 4,
                                    "last_frame": 6,
                                },
                                {
                                    "track_atom_id": "leaf-last",
                                    "observation_count": 2,
                                    "first_frame": 7,
                                    "last_frame": 8,
                                },
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        adjacent_audit = root / "adjacent.json"
        adjacent_audit.write_text(
            json.dumps(
                {
                    "localization_method": (
                        "impure_track_adjacent_boundary_localization"
                    ),
                    "cases": [
                        {
                            "review_id": "u1",
                            "tracklet_key": "leaf-middle",
                            "left_anchor": 4,
                            "right_anchor": 5,
                            "label": "uncertain",
                        },
                        {
                            "review_id": "u2",
                            "tracklet_key": "leaf-middle",
                            "left_anchor": 5,
                            "right_anchor": 6,
                            "label": "uncertain",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        output = root / "selection.json"
        report = build_selection(
            tracklets,
            root_manifest,
            [first_bisection, second_bisection],
            adjacent_audit,
            output,
        )
        assert report["summary"] == {
            "root_atoms": 1,
            "leaf_segments": 3,
            "cross_leaf_boundary_pairs": 2,
            "uncertain_bridge_pairs": 1,
            "review_pairs": 3,
            "ambiguous_observations": 1,
        }
        pairs = [
            (
                event.get("left_stable_frame", event.get("left_frame")),
                event.get("right_stable_frame", event.get("right_frame")),
            )
            for event in report["events"]
        ]
        assert pairs == [(3, 4), (4, 6), (6, 7)]
        assert report["ambiguous_observations"][0]["frame_indices"] == [5]
        assert all(event["boundary_pair"] is True for event in report["events"])
        assert all("boundary_candidate" not in event for event in report["events"])

        second_output = root / "selection-repeat.json"
        build_selection(
            tracklets,
            root_manifest,
            [first_bisection, second_bisection],
            adjacent_audit,
            second_output,
        )
        assert output.read_bytes() == second_output.read_bytes()


if __name__ == "__main__":
    test_lineage_followup_closes_leaf_joins_and_bridges_uncertain_center()
    print("OK: 1 lineage boundary-followup test passed")
