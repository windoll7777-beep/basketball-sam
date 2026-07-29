from __future__ import annotations

import json
import tempfile
from pathlib import Path

from build_track_atom_lineage_followup import build_selection
from detect_track_atom_boundaries import sha256_file


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _adjacent_audit(case: dict) -> dict:
    return {
        "localization_method": "impure_track_adjacent_boundary_localization",
        "advisory_only": True,
        "provisional_single_review": True,
        "training_allowed": False,
        "summary": {"reviewed_boundary_pairs": 1},
        "cases": [{**case, "source_detector": "exhaustive_adjacent"}],
    }


def _fixture(root: Path) -> tuple[Path, Path, list[Path], list[Path]]:
    tracklets = root / "root.jsonl"
    tracklets.write_text(
        "".join(
            json.dumps({"tracklet_key": "root-a", "frame_idx": frame}) + "\n"
            for frame in range(1, 9)
        ),
        encoding="utf-8",
    )
    root_manifest = root / "root-manifest.json"
    _write_json(
        root_manifest,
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
        },
    )
    first_bisection = root / "b1.json"
    _write_json(
        first_bisection,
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
        },
    )
    second_bisection = root / "b2.json"
    _write_json(
        second_bisection,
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
        },
    )
    first_audit = root / "adjacent-1.json"
    _write_json(
        first_audit,
        _adjacent_audit(
            {
                "review_id": "u1",
                "tracklet_key": "leaf-middle",
                "left_anchor": 4,
                "right_anchor": 5,
                "label": "uncertain",
            }
        ),
    )
    second_audit = root / "adjacent-2.json"
    _write_json(
        second_audit,
        _adjacent_audit(
            {
                "review_id": "u2",
                "tracklet_key": "leaf-middle",
                "left_anchor": 5,
                "right_anchor": 6,
                "label": "uncertain",
            }
        ),
    )
    return (
        tracklets,
        root_manifest,
        [first_bisection, second_bisection],
        [first_audit, second_audit],
    )


def test_lineage_followup_closes_leaf_joins_and_bridges_across_audits() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, root_manifest, bisections, adjacent_audits = _fixture(root)
        output = root / "selection.json"
        report = build_selection(
            tracklets,
            root_manifest,
            bisections,
            adjacent_audits,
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
        assert len(report["inputs"]["adjacent_audits"]) == 2
        assert all(event["boundary_pair"] is True for event in report["events"])
        assert all("boundary_candidate" not in event for event in report["events"])

        second_output = root / "selection-repeat.json"
        build_selection(
            tracklets,
            root_manifest,
            bisections,
            adjacent_audits,
            second_output,
        )
        assert output.read_bytes() == second_output.read_bytes()


def test_lineage_followup_rejects_invalid_cases_across_audits() -> None:
    mutations = [
        ("review_id", "u1", "duplicate adjacent review ID"),
        ("left_anchor", 4, "duplicate adjacent boundary pair"),
        ("tracklet_key", "former-parent", "non-leaf atom"),
    ]
    for field, value, expected_message in mutations:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracklets, root_manifest, bisections, adjacent_audits = _fixture(root)
            second_payload = json.loads(
                adjacent_audits[1].read_text(encoding="utf-8")
            )
            second_case = second_payload["cases"][0]
            second_case[field] = value
            if field == "left_anchor":
                second_case["right_anchor"] = 5
            _write_json(adjacent_audits[1], second_payload)
            try:
                build_selection(
                    tracklets,
                    root_manifest,
                    bisections,
                    adjacent_audits,
                    root / "must-not-exist.json",
                )
            except ValueError as exc:
                assert expected_message in str(exc)
            else:
                raise AssertionError(f"invalid adjacent case must fail: {field}")


if __name__ == "__main__":
    test_lineage_followup_closes_leaf_joins_and_bridges_across_audits()
    test_lineage_followup_rejects_invalid_cases_across_audits()
    print("OK: 2 lineage boundary-followup tests passed")
