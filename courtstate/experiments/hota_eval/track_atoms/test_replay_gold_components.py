from __future__ import annotations

import json
from pathlib import Path

import pytest

from detect_track_atom_boundaries import sha256_file
from replay_gold_components import replay_gold_components


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def label(review_id: str, final: str) -> dict:
    return {
        "adjudicated_label": None,
        "family": "test",
        "final_label": final,
        "first_label": final,
        "gold_eligible": final != "uncertain",
        "resolution": "agreed",
        "review_id": review_id,
        "review_order": 1,
        "second_label": final,
        "source_binding_sha256": "f" * 64,
    }


def obs(root: str, leaf: str, frame: int, component: str | None, obj: int = 11) -> dict:
    return {
        "atom_state": "stable",
        "cls": "player",
        "court_x": None,
        "court_y": None,
        "frame_idx": frame,
        "identity_assignment_status": "x",
        "identity_component_id": component,
        "identity_eligible": False,
        "obj_id": obj,
        "score": 0.9,
        "shot_id": 1,
        "source_leaf_track_atom_id": leaf,
        "source_root_track_atom_id": root,
        "source_tracklet_key": "1:11",
        "team_id": None,
        "track_atom_id": component,
        "tracklet_id": obj,
        "tracklet_key": component,
        "training_allowed": False,
        "x1": 1,
        "x2": 2,
        "y1": 1,
        "y2": 2,
    }


def fixture(root: Path) -> dict:
    packages = root / "packages"
    for name in (
        "review-atom-purity-v1","review-atom-purity-v2","review-atom-purity-v3",
        "review-atom-purity-v4","review-whole-track-v1",
        "review-lineage-followup-pkg-v1","review-terminal-adjacent-pkg-v1",
        "review-localized-atom-purity-v1",
    ):
        (packages / name).mkdir(parents=True)
    #  purity 问题:leaf-a pure、leaf-b pure、leaf-c impure(裁决翻转)
    _write_jsonl(
        packages / "review-atom-purity-v1" / "private_manifest.jsonl",
        [
            {"review_id": "q-p1", "review_order": 1, "tracklet_key": "leaf-a", "evidence": []},
            {"review_id": "q-p2", "review_order": 2, "tracklet_key": "leaf-b", "evidence": []},
            {"review_id": "q-p3", "review_order": 3, "tracklet_key": "leaf-c", "evidence": []},
        ],
        )
    for version in (2, 3, 4):
        _write_jsonl(
            packages / f"review-atom-purity-v{version}" / "private_manifest.jsonl", []
        )
    _write_jsonl(
        packages / "review-whole-track-v1" / "private_manifest.jsonl",
        [
            {"review_id": "q-w1", "review_order": 1, "tracklet_key": "1:11", "evidence": []},
            {"review_id": "q-w2", "review_order": 2, "tracklet_key": "1:19", "evidence": []},
            {"review_id": "q-w3", "review_order": 3, "tracklet_key": "1:23", "evidence": []},
        ],
    )
    _write_jsonl(
        packages / "review-lineage-followup-pkg-v1" / "private_manifest.jsonl",
        [
            {
                "review_id": "q-e1",
                "review_order": 1,
                "tracklet_key": "root-1",
                "evidence": [],
                "source_event": {
                    "left_leaf_track_atom_id": "leaf-a",
                    "right_leaf_track_atom_id": "leaf-b",
                },
            },
            {
                "review_id": "q-e2",
                "review_order": 2,
                "tracklet_key": "root-1",
                "evidence": [],
                "source_event": {
                    "left_leaf_track_atom_id": "leaf-b",
                    "right_leaf_track_atom_id": "leaf-c",
                },
            },
        ],
    )
    _write_jsonl(
        packages / "review-terminal-adjacent-pkg-v1" / "private_manifest.jsonl", []
    )
    _write_jsonl(
        packages / "review-localized-atom-purity-v1" / "private_manifest.jsonl",
        [
            {"review_id": "q-l1", "review_order": 1, "tracklet_key": "atom-1", "evidence": []},
        ],
    )
    gold = root / "gold"
    gold.mkdir()
    _write_jsonl(
        gold / "gold_labels.jsonl",
        [
            label("q-p1", "pure_track"),
            label("q-p2", "pure_track"),
            label("q-p3", "impure_track"),
            label("q-w1", "impure_track"),
            label("q-w2", "pure_track"),
            label("q-w3", "uncertain"),
            label("q-e1", "same_identity"),
            label("q-e2", "same_identity"),
            label("q-l1", "pure_track"),
        ],
    )
    components = root / "provisional"
    components.mkdir()
    _write_jsonl(
        components / "component_tracklets.jsonl",
        [
            obs("root-1", "leaf-a", 331, "old-1"),
            obs("root-1", "leaf-a", 332, "old-1"),
            obs("root-1", "leaf-b", 333, "old-1"),
            obs("root-1", "leaf-c", 334, "old-1"),
            obs("root-1", "leaf-c", 335, "old-1"),
        ],
    )
    tracklets = root / "tracklets.jsonl"
    rows = [
        {"shot_id": 1, "tracklet_id": 11, "frame_idx": frame, "cls": "player", "score": 0.9,
         "team_id": None, "x1": 1, "x2": 2, "y1": 1, "y2": 2, "court_x": None, "court_y": None}
        for frame in (331, 332, 333, 334, 335)
    ]
    rows += [
        {"shot_id": 1, "tracklet_id": 19, "frame_idx": 340, "cls": "player", "score": 0.8,
         "team_id": None, "x1": 1, "x2": 2, "y1": 1, "y2": 2, "court_x": None, "court_y": None},
        {"shot_id": 1, "tracklet_id": 23, "frame_idx": 341, "cls": "player", "score": 0.8,
         "team_id": None, "x1": 1, "x2": 2, "y1": 1, "y2": 2, "court_x": None, "court_y": None},
        {"shot_id": 1, "tracklet_id": 35, "frame_idx": 449, "cls": "player", "score": 0.8,
         "team_id": None, "x1": 1, "x2": 2, "y1": 1, "y2": 2, "court_x": None, "court_y": None},
        {"shot_id": 1, "tracklet_id": 35, "frame_idx": 445, "cls": "player", "score": 0.8,
         "team_id": None, "x1": 1, "x2": 2, "y1": 1, "y2": 2, "court_x": None, "court_y": None},
    ]
    _write_jsonl(tracklets, rows)
    localized = root / "localized.json"
    _write_json(
        localized,
        {
            "atoms": [
                {
                    "first_frame": 449,
                    "last_frame": 451,
                    "observation_count": 1,
                    "source_tracklet_key": "1:35",
                    "track_atom_id": "atom-1",
                }
            ],
            "frame_window": {"end": 451, "start": 331},
        },
    )
    return {
        "components": components,
        "gold": gold,
        "localized": localized,
        "packages": packages,
        "tracklets": tracklets,
    }


def run(tmp_path: Path, fx: dict, out: str = "out") -> dict:
    return replay_gold_components(
        gold_labels=fx["gold"],
        component_result=fx["components"],
        tracklets=fx["tracklets"],
        review_packages=fx["packages"],
        localized_manifest=fx["localized"],
        output=tmp_path / out,
    )


def test_gold_replay_structure(tmp_path: Path) -> None:
    manifest = run(tmp_path, fixture(tmp_path))
    summary = manifest["summary"]
    # 9 观察:leaf-a/b 联合 3、leaf-c impure 2 unknown、1:19 pure 1、1:23 unc 1、
    # localized 449 1、445 未覆盖 1
    assert summary["total_observations"] == 9
    assert summary["assigned_observations"] == 5
    assert summary["unknown_observations"] == 4
    assert summary["dropped_observations"] == 0
    report = json.loads(
        (tmp_path / "out" / "identity_components.json").read_text()
    )
    by_source = {}
    for component in report["components"]:
        by_source.setdefault(component["source"], []).append(component)
    lineage = by_source["lineage"][0]
    assert lineage["observation_count"] == 3
    assert lineage["unit_ids"] == ["leaf-a", "leaf-b"]
    assert lineage["review_tier"] == "independent_dual_review"
    assert lineage["provisional_single_review"] is False
    assert by_source["whole_track_pure"][0]["observation_count"] == 1
    assert by_source["localized_pure"][0]["observation_count"] == 1
    assert report["provisional_single_review"] is False
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "component_tracklets.jsonl").read_text().splitlines()
    ]
    leaf_c = [row for row in rows if row["source_leaf_track_atom_id"] == "leaf-c"]
    assert all(row["identity_component_id"] is None for row in leaf_c)
    assert all(row["atom_state"] == "unknown_transition" for row in leaf_c)
    uncovered = [row for row in rows if row["frame_idx"] == 445]
    assert uncovered[0]["identity_component_id"] is None


def test_double_run_byte_identical(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    run(tmp_path, fx, "out1")
    run(tmp_path, fx, "out2")
    for name in ("component_tracklets.jsonl", "identity_components.json"):
        assert sha256_file(tmp_path / "out1" / name) == sha256_file(
            tmp_path / "out2" / name
        )


def test_missing_purity_fails(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    rows = [
        json.loads(line)
        for line in (fx["gold"] / "gold_labels.jsonl").read_text().splitlines()
        if "q-p3" not in line
    ]
    _write_jsonl(fx["gold"] / "gold_labels.jsonl", rows)
    with pytest.raises(ValueError, match="no gold label for q-p3"):
        run(tmp_path, fx)


def test_output_must_not_exist(tmp_path: Path) -> None:
    fx = fixture(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path, fx)
