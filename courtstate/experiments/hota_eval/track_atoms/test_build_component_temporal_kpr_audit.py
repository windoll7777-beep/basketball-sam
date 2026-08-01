from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_component_temporal_kpr_audit import _lineage_relations, build_package
from detect_track_atom_boundaries import sha256_file


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def bound(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def safe_audit(mode: str, cases: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "localization_method": mode,
        "cases": cases,
    }


def component_row(
    root: str,
    leaf: str,
    frame_idx: int,
    raw_tracklet: str,
    component_id: str | None,
) -> dict:
    row = {
        "source_root_track_atom_id": root,
        "source_leaf_track_atom_id": leaf,
        "frame_idx": frame_idx,
        "source_tracklet_key": raw_tracklet,
        "x1": 4,
        "y1": 5,
        "x2": 28,
        "y2": 53,
        "score": 0.9,
        "identity_component_id": component_id,
        "identity_eligible": False,
        "training_allowed": False,
    }
    if component_id is None:
        row.update(
            {
                "tracklet_key": None,
                "track_atom_id": None,
                "identity_assignment_status": "unknown_transition",
            }
        )
    else:
        row.update(
            {
                "tracklet_key": component_id,
                "track_atom_id": component_id,
                "identity_assignment_status": "provisional_reviewed_component",
            }
        )
    return row


def make_fixture(root: Path) -> tuple[Path, Path]:
    frames = root / "frames"
    frames.mkdir()
    for frame_idx in (1, 2, 3, 4, 5, 6, 7, 10, 12, 20, 22):
        image = np.full((64, 48, 3), frame_idx, dtype=np.uint8)
        assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)

    selection = root / "selection.json"
    events = [
        {
            "tracklet_key": "root-a",
            "left_stable_frame": 2,
            "right_stable_frame": 3,
            "left_leaf_track_atom_id": "leaf-a",
            "right_leaf_track_atom_id": "leaf-b",
        },
        {
            "tracklet_key": "root-a",
            "left_stable_frame": 4,
            "right_stable_frame": 5,
            "left_leaf_track_atom_id": "leaf-b",
            "right_leaf_track_atom_id": "leaf-c",
        },
        {
            "tracklet_key": "root-a",
            "left_stable_frame": 5,
            "right_stable_frame": 6,
            "left_leaf_track_atom_id": "leaf-c",
            "right_leaf_track_atom_id": "leaf-u",
        },
        {
            "tracklet_key": "root-a",
            "left_stable_frame": 6,
            "right_stable_frame": 7,
            "left_leaf_track_atom_id": "leaf-u",
            "right_leaf_track_atom_id": "leaf-v",
        },
    ]
    write_json(selection, {"events": events})
    lineage = root / "lineage.json"
    lineage_cases = [
        {
            "review_id": f"lineage-{index}",
            "tracklet_key": event["tracklet_key"],
            "left_anchor": event["left_stable_frame"],
            "right_anchor": event["right_stable_frame"],
            "label": label,
            "source_detector": "human_followup",
        }
        for index, (event, label) in enumerate(
            zip(
                events,
                (
                    "same_identity",
                    "different_identity",
                    "same_identity",
                    "uncertain",
                ),
                strict=True,
            ),
            1,
        )
    ]
    write_json(
        lineage,
        safe_audit("track_atom_lineage_boundary_followup", lineage_cases),
    )
    terminal_one = root / "terminal-one.json"
    write_json(
        terminal_one,
        safe_audit(
            "impure_track_adjacent_boundary_localization",
            [
                {
                    "review_id": "terminal-different",
                    "tracklet_key": "leaf-terminal-diff",
                    "left_anchor": 10,
                    "right_anchor": 12,
                    "label": "different_identity",
                    "source_detector": "exhaustive_adjacent",
                }
            ],
        ),
    )
    terminal_two = root / "terminal-two.json"
    write_json(
        terminal_two,
        safe_audit(
            "impure_track_adjacent_boundary_localization",
            [
                {
                    "review_id": "terminal-same",
                    "tracklet_key": "leaf-terminal-same",
                    "left_anchor": 20,
                    "right_anchor": 22,
                    "label": "same_identity",
                    "source_detector": "exhaustive_adjacent",
                }
            ],
        ),
    )

    component_result = root / "components"
    component_result.mkdir()
    rows = [
        component_row("root-a", "leaf-a", 1, "1:1", "component-a"),
        component_row("root-a", "leaf-a", 2, "1:1", "component-a"),
        component_row("root-a", "leaf-b", 3, "1:1", "component-a"),
        component_row("root-a", "leaf-b", 4, "1:1", "component-a"),
        component_row("root-a", "leaf-c", 5, "1:1", "component-b"),
        component_row("root-a", "leaf-u", 6, "1:1", None),
        component_row("root-a", "leaf-v", 7, "1:1", None),
        component_row("root-b", "leaf-terminal-diff", 10, "1:2", "component-c"),
        component_row("root-b", "leaf-terminal-diff", 12, "1:2", "component-d"),
        component_row("root-c", "leaf-terminal-same", 20, "1:3", "component-e"),
        component_row("root-c", "leaf-terminal-same", 22, "1:3", "component-e"),
    ]
    write_jsonl(component_result / "component_tracklets.jsonl", rows)
    components = [
        {
            "identity_component_id": component_id,
            "root_track_atom_id": root_key,
            "frame_indices": frame_indices,
            "observation_count": len(frame_indices),
            "identity_eligible": False,
            "training_allowed": False,
            "provisional_single_review": True,
        }
        for component_id, root_key, frame_indices in (
            ("component-a", "root-a", [1, 2, 3, 4]),
            ("component-b", "root-a", [5]),
            ("component-c", "root-b", [10]),
            ("component-d", "root-b", [12]),
            ("component-e", "root-c", [20, 22]),
        )
    ]
    summary = {
        "provisional_identity_components": 5,
        "assigned_observations": 9,
        "unknown_observations": 2,
        "total_observations": 11,
        "dropped_observations": 0,
    }
    report = {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "identity_eligible": False,
        "training_allowed": False,
        "summary": summary,
        "components": components,
        "inputs": {
            "selection": bound(selection),
            "lineage_audit": bound(lineage),
            "terminal_adjacent_audits": [bound(terminal_one), bound(terminal_two)],
        },
    }
    write_json(component_result / "identity_components.json", report)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "provisional_single_review": True,
        "identity_eligible": False,
        "training_allowed": False,
        "summary": summary,
        "outputs": {
            "identity_components.json": sha256_file(
                component_result / "identity_components.json"
            ),
            "component_tracklets.jsonl": sha256_file(
                component_result / "component_tracklets.jsonl"
            ),
        },
    }
    write_json(component_result / "manifest.json", manifest)
    return component_result, frames


def test_component_package_is_private_safe_and_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        component_result, frames = make_fixture(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_package(
            component_result, frames, first, 2, 5, competition="CBA"
        )
        second_manifest = build_package(
            component_result, frames, second, 2, 5, competition="CBA"
        )
        for name in (
            "manifest.json",
            "samples.jsonl",
            "private_cases.jsonl",
            "pose_tracks.jsonl",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()
        assert first_manifest == second_manifest
        assert first_manifest["competition"] == "CBA"
        assert first_manifest["summary"] == {
            "reviewed_relations": 6,
            "eligible_relations": 4,
            "excluded_relations": 2,
            "reviewed_labels": {
                "different_identity": 2,
                "same_identity": 3,
                "uncertain": 1,
            },
            "eligible_labels": {"different_identity": 2, "same_identity": 2},
            "exclusion_reasons": {
                "endpoint_not_in_safe_component": 1,
                "reviewed_uncertain": 1,
            },
            "relation_sources": {
                "lineage_followup": 4,
                "terminal_adjacent_1": 1,
                "terminal_adjacent_2": 1,
            },
            "unique_samples": 9,
            "unique_frames": 9,
            "mean_samples_per_eligible_side": 1.375,
        }
        samples = [
            json.loads(line)
            for line in (first / "samples.jsonl").read_text().splitlines()
        ]
        forbidden = {
            "label",
            "identity_component_id",
            "left_component_id",
            "right_component_id",
            "provisional_metric_eligible",
        }
        assert all(not (forbidden & set(sample)) for sample in samples)


def test_component_output_tamper_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        component_result, frames = make_fixture(root)
        report_path = component_result / "identity_components.json"
        report_path.write_text(report_path.read_text() + " ", encoding="utf-8")
        try:
            build_package(component_result, frames, root / "out", competition="CBA")
        except ValueError as error:
            assert "checksum mismatch" in str(error)
        else:
            raise AssertionError("tampered component result was accepted")


def test_non_cba_competition_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        component_result, frames = make_fixture(root)
        try:
            build_package(
                component_result, frames, root / "out", competition="FIBA"
            )
        except ValueError as error:
            assert "competition must be CBA" in str(error)
        else:
            raise AssertionError("non-CBA competition was accepted")


def test_duplicate_lineage_case_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        component_result, _ = make_fixture(root)
        report = json.loads(
            (component_result / "identity_components.json").read_text()
        )
        lineage_path = Path(report["inputs"]["lineage_audit"]["path"])
        lineage = json.loads(lineage_path.read_text())
        lineage["cases"][-1] = dict(lineage["cases"][0])
        write_json(lineage_path, lineage)
        report["inputs"]["lineage_audit"]["sha256"] = sha256_file(lineage_path)
        try:
            _lineage_relations(report)
        except ValueError as error:
            assert "duplicate lineage audit relation" in str(error)
        else:
            raise AssertionError("duplicate lineage relation was accepted")


if __name__ == "__main__":
    test_component_package_is_private_safe_and_deterministic()
    test_component_output_tamper_fails_closed()
    test_non_cba_competition_fails_closed()
    test_duplicate_lineage_case_fails_closed()
    print("OK: 4 component temporal KPR package tests passed")
