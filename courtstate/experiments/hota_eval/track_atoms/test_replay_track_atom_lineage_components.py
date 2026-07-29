from __future__ import annotations

import json
import tempfile
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from replay_track_atom_lineage_components import build_components


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _meta(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def _fixture(
    root: Path,
    *,
    left_purity: str = "pure_track",
    right_purity: str = "pure_track",
    join_label: str = "same_identity",
) -> tuple[Path, Path, Path]:
    tracklets = root / "root.jsonl"
    tracklets.write_text(
        "".join(
            json.dumps(
                {
                    "tracklet_key": "root-a",
                    "track_atom_id": "root-a",
                    "source_tracklet_key": "raw-a",
                    "frame_idx": frame,
                    "identity_eligible": False,
                    "training_allowed": False,
                },
                sort_keys=True,
            )
            + "\n"
            for frame in range(1, 7)
        ),
        encoding="utf-8",
    )
    first_manifest = root / "b1.json"
    _write_json(
        first_manifest,
        {
            "atoms": [
                {
                    "track_atom_id": "root-a",
                    "observation_count": 6,
                    "first_frame": 1,
                    "last_frame": 6,
                }
            ],
            "identity_eligible": False,
            "training_allowed": False,
            "outputs": {"root.jsonl": sha256_file(tracklets)},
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
                            "observation_count": 3,
                            "first_frame": 4,
                            "last_frame": 6,
                        },
                    ],
                }
            ],
        },
    )
    purity_audit = root / "purity.json"
    tracks = [
        {
            "tracklet_key": "leaf-left",
            "label": left_purity,
            "observation_count": 3,
        },
        {
            "tracklet_key": "leaf-right",
            "label": right_purity,
            "observation_count": 3,
        },
    ]
    counts = {
        label: sum(track["label"] == label for track in tracks)
        for label in ("pure_track", "impure_track", "uncertain")
    }
    _write_json(
        purity_audit,
        {
            "advisory_only": True,
            "provisional_single_review": True,
            "gold_eligible": False,
            "production_change_allowed": False,
            "training_allowed": False,
            "summary": {
                "reviewed_raw_tracks": 2,
                "pure_tracks": counts["pure_track"],
                "impure_tracks": counts["impure_track"],
                "uncertain_tracks": counts["uncertain"],
            },
            "tracks": tracks,
        },
    )
    second_manifest = root / "b2.json"
    _write_json(
        second_manifest,
        {
            "identity_eligible": False,
            "training_allowed": False,
            "inputs": {
                "source_manifest": _meta(first_manifest),
                "purity_audit": _meta(purity_audit),
            },
            "parents": [],
        },
    )

    adjacent_cases = []
    if left_purity == "impure_track":
        adjacent_cases = [
            {
                "review_id": "terminal-1",
                "review_order": 1,
                "tracklet_key": "leaf-left",
                "left_anchor": 1,
                "right_anchor": 2,
                "label": "different_identity",
                "source_detector": "exhaustive_adjacent",
            },
            {
                "review_id": "terminal-2",
                "review_order": 2,
                "tracklet_key": "leaf-left",
                "left_anchor": 2,
                "right_anchor": 3,
                "label": "same_identity",
                "source_detector": "exhaustive_adjacent",
            },
        ]
    adjacent_package = root / "adjacent-package"
    adjacent_package.mkdir()
    adjacent_private = adjacent_package / "private_manifest.jsonl"
    adjacent_private.write_text(
        "".join(
            json.dumps(
                {
                    "review_id": case["review_id"],
                    "review_order": case["review_order"],
                    "tracklet_key": case["tracklet_key"],
                    "left_anchor": case["left_anchor"],
                    "right_anchor": case["right_anchor"],
                },
                sort_keys=True,
            )
            + "\n"
            for case in adjacent_cases
        ),
        encoding="utf-8",
    )
    adjacent_package_manifest = adjacent_package / "manifest.json"
    _write_json(
        adjacent_package_manifest,
        {
            "outputs": {
                "private_manifest.jsonl": sha256_file(adjacent_private),
            }
        },
    )
    adjacent_decisions = root / "adjacent-decisions.jsonl"
    adjacent_decisions.write_text(
        "".join(
            json.dumps(
                {
                    "review_id": case["review_id"],
                    "review_order": case["review_order"],
                    "label": case["label"],
                },
                sort_keys=True,
            )
            + "\n"
            for case in adjacent_cases
        ),
        encoding="utf-8",
    )
    adjacent_result = root / "adjacent-result"
    adjacent_audit = adjacent_result / "impure_boundary_localization.json"
    _write_json(
        adjacent_audit,
        {
            "localization_method": "impure_track_adjacent_boundary_localization",
            "advisory_only": True,
            "provisional_single_review": True,
            "training_allowed": False,
            "summary": {"reviewed_boundary_pairs": len(adjacent_cases)},
            "cases": adjacent_cases,
            "inputs": {
                "package_manifest": _meta(adjacent_package_manifest),
                "decisions": _meta(adjacent_decisions),
            },
        },
    )
    _write_json(
        adjacent_result / "manifest.json",
        {
            "outputs": {
                "impure_boundary_localization.json": sha256_file(adjacent_audit),
                "submitted_decisions.jsonl": sha256_file(adjacent_decisions),
            }
        },
    )
    event = {
        "tracklet_key": "root-a",
        "boundary_pair": True,
        "source_detector": "human_followup",
        "localization_reason": "unreviewed_sibling_partition_boundary",
        "split_after_frame": 3,
        "left_stable_frame": 3,
        "right_stable_frame": 4,
        "left_leaf_track_atom_id": "leaf-left",
        "right_leaf_track_atom_id": "leaf-right",
    }
    selection = root / "selection.json"
    _write_json(
        selection,
        {
            "review_mode": "track_atom_lineage_boundary_followup",
            "advisory_only": True,
            "label_informed_selection": True,
            "held_out_evaluation": False,
            "events": [event],
            "inputs": {
                "root_tracklets": _meta(tracklets),
                "root_manifest": _meta(first_manifest),
                "bisection_manifests": [
                    _meta(first_manifest),
                    _meta(second_manifest),
                ],
                "adjacent_audits": [_meta(adjacent_audit)],
            },
        },
    )

    package = root / "package"
    private_manifest = package / "private_manifest.jsonl"
    package.mkdir()
    private_manifest.write_text(
        json.dumps(
            {
                "review_id": "join-1",
                "review_order": 1,
                "tracklet_key": "root-a",
                "left_anchor": 3,
                "right_anchor": 4,
                "source_event": event,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    package_manifest = package / "manifest.json"
    _write_json(
        package_manifest,
        {
            "inputs": {"ledgers": [_meta(selection)]},
            "outputs": {
                "private_manifest.jsonl": sha256_file(private_manifest),
            },
        },
    )
    decisions = root / "decisions.jsonl"
    decisions.write_text(
        json.dumps(
            {
                "review_id": "join-1",
                "review_order": 1,
                "label": join_label,
                "review_seconds": 1,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    result = root / "result"
    lineage_audit = result / "impure_boundary_localization.json"
    lineage_case = {
        "review_id": "join-1",
        "review_order": 1,
        "tracklet_key": "root-a",
        "left_anchor": 3,
        "right_anchor": 4,
        "label": join_label,
        "source_detector": "human_followup",
    }
    label_counts = {
        label: int(join_label == label)
        for label in ("same_identity", "different_identity", "uncertain")
    }
    _write_json(
        lineage_audit,
        {
            "advisory_only": True,
            "label_informed_selection": True,
            "provisional_single_review": True,
            "gold_eligible": False,
            "production_change_allowed": False,
            "training_allowed": False,
            "localization_method": "track_atom_lineage_boundary_followup",
            "summary": {
                "reviewed_boundary_pairs": 1,
                "same_boundary_pairs": label_counts["same_identity"],
                "different_boundary_pairs": label_counts["different_identity"],
                "uncertain_boundary_pairs": label_counts["uncertain"],
            },
            "cases": [lineage_case],
            "inputs": {
                "package_manifest": _meta(package_manifest),
                "decisions": _meta(decisions),
            },
        },
    )
    _write_json(
        result / "manifest.json",
        {
            "outputs": {
                "impure_boundary_localization.json": sha256_file(lineage_audit),
                "submitted_decisions.jsonl": sha256_file(decisions),
            }
        },
    )
    return selection, lineage_audit, purity_audit


def test_replay_unions_only_reviewed_same_edges_and_is_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selection, lineage_audit, _ = _fixture(root)
        first = root / "first"
        second = root / "second"
        manifest = build_components(selection, lineage_audit, first)
        build_components(selection, lineage_audit, second)
        assert manifest["summary"]["provisional_identity_components"] == 1
        assert manifest["summary"]["assigned_observations"] == 6
        assert manifest["summary"]["unknown_observations"] == 0
        for name in (
            "manifest.json",
            "identity_components.json",
            "component_tracklets.jsonl",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()


def test_replay_does_not_propagate_same_through_uncertain_leaf() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selection, lineage_audit, _ = _fixture(root, right_purity="uncertain")
        output = root / "output"
        manifest = build_components(selection, lineage_audit, output)
        assert manifest["summary"]["provisional_identity_components"] == 1
        assert manifest["summary"]["assigned_observations"] == 3
        assert manifest["summary"]["unknown_observations"] == 3
        assert manifest["summary"]["blocked_same_join_edges_due_to_unknown"] == 1
        rows = [
            json.loads(line)
            for line in (output / "component_tracklets.jsonl").read_text().splitlines()
        ]
        assert all(row["track_atom_id"] is None for row in rows[3:])


def test_replay_splits_terminal_impure_leaf_on_exact_adjacent_different() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selection, lineage_audit, _ = _fixture(
            root,
            left_purity="impure_track",
            join_label="different_identity",
        )
        manifest = build_components(selection, lineage_audit, root / "output")
        assert manifest["summary"]["terminal_resolved_impure_leaf_segments"] == 1
        assert manifest["summary"]["terminal_unresolved_impure_leaf_segments"] == 0
        assert manifest["summary"]["provisional_identity_components"] == 3
        assert manifest["summary"]["assigned_observations"] == 6


def test_replay_rejects_modified_bound_purity_audit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selection, lineage_audit, purity_audit = _fixture(root)
        purity_audit.write_text(purity_audit.read_text() + "\n", encoding="utf-8")
        try:
            build_components(selection, lineage_audit, root / "must-not-exist")
        except ValueError as exc:
            assert "purity audit checksum mismatch" in str(exc)
        else:
            raise AssertionError("modified bound purity audit must fail closed")


if __name__ == "__main__":
    test_replay_unions_only_reviewed_same_edges_and_is_deterministic()
    test_replay_does_not_propagate_same_through_uncertain_leaf()
    test_replay_splits_terminal_impure_leaf_on_exact_adjacent_different()
    test_replay_rejects_modified_bound_purity_audit()
    print("OK: 4 lineage-component replay tests passed")
