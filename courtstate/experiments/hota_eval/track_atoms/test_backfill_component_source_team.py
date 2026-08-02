from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from backfill_component_source_team import backfill_source_team
from detect_track_atom_boundaries import sha256_file


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def component_row(frame_idx: int, tracklet_id: int = 7) -> dict:
    return {
        "frame_idx": frame_idx,
        "identity_assignment_status": "provisional_reviewed_component",
        "identity_component_id": "component-a",
        "identity_eligible": False,
        "score": 0.9,
        "shot_id": 1,
        "source_root_track_atom_id": "root-0",
        "track_atom_id": "component-a",
        "tracklet_id": tracklet_id,
        "tracklet_key": "component-a",
        "training_allowed": False,
        "x1": 20,
        "x2": 60,
        "y1": 20,
        "y2": 100,
    }


def fixture(root: Path, *, team: str = "A") -> tuple[Path, Path]:
    result = root / "components"
    result.mkdir()
    rows = [component_row(frame_idx) for frame_idx in range(4)]
    rows_path = result / "component_tracklets.jsonl"
    report_path = result / "identity_components.json"
    write_rows(rows_path, rows)
    summary = {
        "assigned_observations": 4,
        "dropped_observations": 0,
        "provisional_identity_components": 1,
        "total_observations": 4,
        "unknown_observations": 0,
    }
    write_json(
        report_path,
        {
            "advisory_only": True,
            "components": [
                {
                    "first_frame": 0,
                    "frame_indices": [0, 1, 2, 3],
                    "identity_component_id": "component-a",
                    "identity_eligible": False,
                    "last_frame": 3,
                    "observation_count": 4,
                    "provisional_single_review": True,
                    "root_track_atom_id": "root-0",
                    "training_allowed": False,
                }
            ],
            "gold_eligible": False,
            "identity_eligible": False,
            "production_change_allowed": False,
            "provisional_single_review": True,
            "summary": summary,
            "training_allowed": False,
        },
    )
    write_json(
        result / "manifest.json",
        {
            "advisory_only": True,
            "identity_eligible": False,
            "outputs": {
                "component_tracklets.jsonl": sha256_file(rows_path),
                "identity_components.json": sha256_file(report_path),
            },
            "provisional_single_review": True,
            "summary": summary,
            "training_allowed": False,
        },
    )
    tracks_team = root / "tracks_team.jsonl"
    write_rows(
        tracks_team,
        [
            {
                "frame_idx": frame_idx,
                "shot_id": 1,
                "team": team,
                "tracklet_id": 7,
            }
            for frame_idx in range(4)
        ],
    )
    return result, tracks_team


def gold_fixture(root: Path) -> tuple[Path, Path]:
    result = root / "components"
    result.mkdir()
    rows = []
    for frame_idx in range(4):
        rows.append(
            component_row(frame_idx)
            | {
                "identity_assignment_status": "gold_reviewed_component",
                "review_tier": "independent_dual_review",
                "source_tracklet_key": "1:7",
            }
        )
    rows_path = result / "component_tracklets.jsonl"
    report_path = result / "identity_components.json"
    write_rows(rows_path, rows)
    summary = {
        "assigned_observations": 4,
        "dropped_observations": 0,
        "gold_identity_components": 1,
        "total_observations": 4,
        "unknown_observations": 0,
    }
    write_json(
        report_path,
        {
            "advisory_only": True,
            "components": [
                {
                    "first_frame": 0,
                    "frame_indices": [0, 1, 2, 3],
                    "gold_eligible": True,
                    "identity_component_id": "component-a",
                    "identity_eligible": False,
                    "last_frame": 3,
                    "observation_count": 4,
                    "provisional_single_review": False,
                    "review_tier": "independent_dual_review",
                    "source_tracklet_keys": ["1:7"],
                    "training_allowed": False,
                }
            ],
            "gold_eligible": True,
            "identity_eligible": False,
            "production_change_allowed": False,
            "provisional_single_review": False,
            "review_tier": "independent_dual_review",
            "summary": summary,
            "training_allowed": False,
        },
    )
    write_json(
        result / "manifest.json",
        {
            "advisory_only": True,
            "outputs": {
                "component_tracklets.jsonl": sha256_file(rows_path),
                "identity_components.json": sha256_file(report_path),
            },
            "provisional_single_review": False,
            "review_tier": "independent_dual_review",
            "summary": summary,
            "training_allowed": False,
        },
    )
    tracks_team = root / "tracks_team.jsonl"
    write_rows(
        tracks_team,
        [
            {
                "frame_idx": frame_idx,
                "shot_id": 1,
                "team": "A",
                "tracklet_id": 7,
            }
            for frame_idx in range(4)
        ],
    )
    return result, tracks_team


def test_gold_backfill_joins_source_team_and_flags(tmp_path: Path) -> None:
    result, tracks_team = gold_fixture(tmp_path)
    output = tmp_path / "out"
    manifest = backfill_source_team(
        competition="CBA",
        component_result=result,
        tracks_team=tracks_team,
        output=output,
        review_tier="independent_dual_review",
    )
    rows = [
        json.loads(line)
        for line in (output / "component_tracklets.jsonl").read_text().splitlines()
    ]
    assert all(row["source_team"] == "A" for row in rows)
    assert all(row["review_tier"] == "independent_dual_review" for row in rows)
    assert manifest["review_tier"] == "independent_dual_review"
    assert manifest["gold_eligible"] is True
    assert manifest["provisional_single_review"] is False
    assert manifest["identity_eligible"] is False
    assert manifest["training_allowed"] is False
    assert manifest["advisory_only"] is True
    assert manifest["competition"] == "CBA"
    assert manifest["derived_from"]["team_evidence_source"]["sha256"] == sha256_file(
        tracks_team
    )


def test_gold_backfill_rejects_provisional_input(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path)
    with pytest.raises(ValueError, match="unsafe flags"):
        backfill_source_team(
            competition="CBA",
            component_result=result,
            tracks_team=tracks_team,
            output=tmp_path / "out",
            review_tier="independent_dual_review",
        )
    assert not (tmp_path / "out").exists()


def test_provisional_backfill_rejects_gold_input(tmp_path: Path) -> None:
    result, tracks_team = gold_fixture(tmp_path)
    with pytest.raises(ValueError, match="unsafe flags"):
        backfill_source_team(
            competition="CBA",
            component_result=result,
            tracks_team=tracks_team,
            output=tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


def test_backfill_joins_source_team(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path)
    output = tmp_path / "out"
    manifest = backfill_source_team(
        competition="CBA",
        component_result=result,
        tracks_team=tracks_team,
        output=output,
    )
    rows = [
        json.loads(line)
        for line in (output / "component_tracklets.jsonl").read_text().splitlines()
    ]
    assert all(row["source_team"] == "A" for row in rows)
    assert manifest["outputs"]["component_tracklets.jsonl"] == sha256_file(
        output / "component_tracklets.jsonl"
    )
    assert manifest["outputs"]["identity_components.json"] == sha256_file(
        result / "identity_components.json"
    )
    assert manifest["advisory_only"] is True
    assert manifest["identity_eligible"] is False
    assert manifest["training_allowed"] is False
    assert manifest["derived_from"]["team_evidence_source"]["sha256"] == sha256_file(
        tracks_team
    )
    assert manifest["derived_from"]["source_manifest"]["sha256"] == sha256_file(
        result / "manifest.json"
    )


def test_missing_assignment_fails_closed(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path)
    rows = [
        json.loads(line) for line in tracks_team.read_text().splitlines()
    ][1:]
    write_rows(tracks_team, rows)
    with pytest.raises(ValueError, match="no team assignment"):
        backfill_source_team(
            competition="CBA",
            component_result=result,
            tracks_team=tracks_team,
            output=tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


def test_conflicting_assignment_fails(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path)
    with tracks_team.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {"frame_idx": 0, "shot_id": 1, "team": "B", "tracklet_id": 7},
                sort_keys=True,
            )
            + "\n"
        )
    with pytest.raises(ValueError, match="conflicting team"):
        backfill_source_team(
            competition="CBA",
            component_result=result,
            tracks_team=tracks_team,
            output=tmp_path / "out",
        )


def test_invalid_team_value_fails(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path, team="home")
    with pytest.raises(ValueError, match="invalid team"):
        backfill_source_team(
            competition="CBA",
            component_result=result,
            tracks_team=tracks_team,
            output=tmp_path / "out",
        )


def test_output_must_not_exist(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(FileExistsError):
        backfill_source_team(
            competition="CBA",
            component_result=result,
            tracks_team=tracks_team,
            output=output,
        )


def test_competition_must_be_cba(tmp_path: Path) -> None:
    result, tracks_team = fixture(tmp_path)
    with pytest.raises(ValueError, match="competition"):
        backfill_source_team(
            competition="NBA",
            component_result=result,
            tracks_team=tracks_team,
            output=tmp_path / "out",
        )
