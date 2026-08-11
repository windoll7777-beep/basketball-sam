from __future__ import annotations

import json
from pathlib import Path

import pytest

from audit_automatic_identity_benchmark_readiness import (
    ReadinessError,
    audit_benchmark,
    main,
    sha256_file,
)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def binding(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def make_gold(
    root: Path,
    game: str,
    *,
    cross_raw_component: bool,
    enriched: bool,
) -> dict:
    package = root / f"gold-{game}"
    package.mkdir()
    rows = []
    raw_keys = ("1:1", "1:2") if cross_raw_component else ("1:1", "1:1")
    for frame, raw in enumerate(raw_keys):
        row = {
            "cls": "player",
            "court_x": 100.0 if enriched else None,
            "court_y": 200.0 if enriched else None,
            "frame_idx": frame,
            "h_source": "sampled" if enriched else None,
            "identity_component_id": f"component-{game}",
            "jersey_number": 22 if enriched else None,
            "source_tracklet_key": raw,
            "shot_id": int(raw.split(":")[0]),
            "team_id": "A" if enriched else None,
            "tracklet_id": int(raw.split(":")[1]),
        }
        rows.append(row)
    write_jsonl(package / "component_tracklets.jsonl", rows)
    write_json(
        package / "identity_components.json",
        {"components": [{"identity_component_id": f"component-{game}"}]},
    )
    manifest = {
        "outputs": {
            "component_tracklets.jsonl": sha256_file(
                package / "component_tracklets.jsonl"
            ),
            "identity_components.json": sha256_file(
                package / "identity_components.json"
            ),
        },
        "review_tier": "independent_dual_review",
    }
    write_json(package / "manifest.json", manifest)
    return {
        "expected": {
            "assigned_observations": 2,
            "components": 1,
            "observations": 2,
            "unknown_observations": 0,
        },
        "game": game,
        "manifest_sha256": sha256_file(package / "manifest.json"),
        "package": str(package),
    }


def make_fixture(
    root: Path,
    *,
    connector_ready: bool,
    enriched: bool,
) -> Path:
    gold = [
        make_gold(
            root,
            f"game-{index}",
            cross_raw_component=connector_ready,
            enriched=enriched,
        )
        for index in range(3)
    ]
    ledger = root / "temporal.jsonl"
    pairs = [
        {
            "game": "game-0",
            "label": "same_identity",
            "left_tracklet_key": "1:1" if connector_ready else "1:1",
            "review_id": "same",
            "right_tracklet_key": "1:2" if connector_ready else "1:1",
        },
        {
            "game": "game-1",
            "label": "different_identity",
            "left_tracklet_key": "1:3" if connector_ready else "1:3",
            "review_id": "different",
            "right_tracklet_key": "1:4" if connector_ready else "1:3",
        },
        {
            "game": "game-2",
            "label": "same_identity",
            "left_tracklet_key": "1:5",
            "review_id": "held",
            "right_tracklet_key": "1:6",
        },
    ]
    write_jsonl(ledger, pairs)
    held = root / "held.json"
    write_json(held, {"pairs": [{"pair": "game-2::held"}]})
    config = root / "config.json"
    write_json(
        config,
        {
            "gold_games": gold,
            "temporal": {
                "clean_pairs": 2,
                "held": binding(held),
                "held_pairs": 1,
                "ledger": binding(ledger),
                "total_pairs": 3,
            },
            "test10_opened": False,
        },
    )
    return config


def add_standalone_court_evidence(root: Path, config: Path) -> None:
    payload = json.loads(config.read_text())
    entries = []
    for gold_entry in payload["gold_games"]:
        game = gold_entry["game"]
        gold_rows = [
            json.loads(line)
            for line in (
                Path(gold_entry["package"]) / "component_tracklets.jsonl"
            ).read_text().splitlines()
            if line.strip()
        ]
        package = root / f"court-{game}"
        package.mkdir()
        court_rows = []
        for row in gold_rows:
            court_rows.append(
                {
                    **row,
                    "court_region": "inside",
                    "court_x": 100.0,
                    "court_y": 200.0,
                    "h_source": "flowed",
                }
            )
        rows_path = package / "tracklets_court.jsonl"
        write_jsonl(rows_path, court_rows)
        manifest = {
            "advisory_only": True,
            "game": game,
            "gold_eligible": False,
            "outputs": {"tracklets_court.jsonl": sha256_file(rows_path)},
            "production_change_allowed": False,
            "test10_opened": False,
            "training_allowed": False,
        }
        manifest_path = package / "manifest.json"
        write_json(manifest_path, manifest)
        entries.append(
            {
                "game": game,
                "manifest_sha256": sha256_file(manifest_path),
                "package": str(package),
            }
        )
    payload["court_evidence"] = entries
    write_json(config, payload)


def add_owner_connector_gold(root: Path, config: Path) -> None:
    package = root / "connector-gold"
    package.mkdir()
    rows = [
        {
            "evaluation_eligible": True,
            "exclusion_reason": None,
            "game": "game-0",
            "label": "same_identity",
            "left_raw_track_key": "1:1",
            "review_id": "same",
            "review_tier": "owner_single_review",
            "right_raw_track_key": "1:2",
        },
        {
            "evaluation_eligible": True,
            "exclusion_reason": None,
            "game": "game-1",
            "label": "different_identity",
            "left_raw_track_key": "1:3",
            "review_id": "different",
            "review_tier": "owner_single_review",
            "right_raw_track_key": "1:4",
        },
        {
            "evaluation_eligible": False,
            "exclusion_reason": "uncertain",
            "game": "game-2",
            "label": "uncertain",
            "left_raw_track_key": "1:5",
            "review_id": "excluded",
            "review_tier": "owner_single_review",
            "right_raw_track_key": "1:6",
        },
    ]
    reviewed = package / "reviewed_relations.jsonl"
    write_jsonl(reviewed, rows)
    manifest = {
        "competition": "CBA",
        "development_gold_eligible": True,
        "evaluation_allowed": True,
        "global_candidate_universe_complete": False,
        "independent_dual_review": False,
        "outputs": {"reviewed_relations.jsonl": sha256_file(reviewed)},
        "production_change_allowed": False,
        "review_tier": "owner_single_review",
        "schema_version": 1,
        "summary": {
            "eligible_owner_reviewed_labels": {
                "different_identity": 1,
                "same_identity": 1,
            },
            "excluded_owner_reviewed_pairs": 1,
        },
        "test10_opened": False,
        "training_allowed": False,
    }
    manifest_path = package / "manifest.json"
    write_json(manifest_path, manifest)
    payload = json.loads(config.read_text())
    payload["connector_gold"] = {
        "manifest_sha256": sha256_file(manifest_path),
        "package": str(package),
    }
    write_json(config, payload)


def test_current_shape_is_purity_ready_but_connector_not_ready(tmp_path: Path) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    report = audit_benchmark(config, tmp_path)
    assert report["splitter_bakeoff_ready"] is True
    assert report["proxy_connector_bakeoff_allowed"] is True
    assert report["proxy_only_until_real_cross_track_gold"] is True
    assert report["production_promotion_ready"] is False
    assert report["gates"]["purity_ready"]["passed"] is True
    assert report["gates"]["real_cross_track_connector_ready"]["passed"] is False
    assert report["gates"]["named_identity_ready"]["passed"] is False
    assert report["gates"]["court_evidence_ready"]["passed"] is False
    assert report["benchmark"]["temporal"]["questionable_held_pairs"] == 1
    assert report["benchmark"]["temporal"]["clean_pairs"] == 2


def test_standalone_v46_court_packages_make_only_court_gate_ready(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    add_standalone_court_evidence(tmp_path, config)
    report = audit_benchmark(config, tmp_path)
    assert report["gates"]["court_evidence_ready"]["passed"] is True
    assert report["gates"]["court_evidence_ready"]["evidence"] == {
        "games": 3,
        "observations": 6,
    }
    assert report["gates"]["named_identity_ready"]["passed"] is False
    assert report["production_promotion_ready"] is False
    assert set(report["benchmark"]["court_evidence"]) == {
        "game-0",
        "game-1",
        "game-2",
    }


def test_standalone_court_missing_exact_gold_key_fails_closed(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    add_standalone_court_evidence(tmp_path, config)
    payload = json.loads(config.read_text())
    entry = payload["court_evidence"][0]
    package = Path(entry["package"])
    rows_path = package / "tracklets_court.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    write_jsonl(rows_path, rows[:-1])
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["tracklets_court.jsonl"] = sha256_file(rows_path)
    write_json(manifest_path, manifest)
    entry["manifest_sha256"] = sha256_file(manifest_path)
    write_json(config, payload)
    with pytest.raises(ReadinessError, match="no exact court match"):
        audit_benchmark(config, tmp_path)


def test_owner_connector_gold_makes_real_connector_gate_ready(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    add_owner_connector_gold(tmp_path, config)
    report = audit_benchmark(config, tmp_path)
    gate = report["gates"]["real_cross_track_connector_ready"]
    assert gate["passed"] is True
    assert report["proxy_only_until_real_cross_track_gold"] is False
    assert report["benchmark"]["connector_gold"]["same_identity_pairs"] == 1
    assert report["benchmark"]["connector_gold"]["different_identity_pairs"] == 1
    assert report["benchmark"]["connector_gold"]["review_tier"] == (
        "owner_single_review"
    )
    assert report["benchmark"]["connector_gold"][
        "global_candidate_universe_complete"
    ] is False


def test_owner_connector_gold_checksum_tamper_fails_closed(
    tmp_path: Path,
) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    add_owner_connector_gold(tmp_path, config)
    payload = json.loads(config.read_text())
    payload["connector_gold"]["manifest_sha256"] = "0" * 64
    write_json(config, payload)
    with pytest.raises(ReadinessError, match="manifest checksum mismatch"):
        audit_benchmark(config, tmp_path)


def test_fully_bound_cross_track_fixture_passes(tmp_path: Path) -> None:
    config = make_fixture(tmp_path, connector_ready=True, enriched=True)
    output = tmp_path / "out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 0
    report = json.loads((output / "readiness_report.json").read_text())
    assert report["production_promotion_ready"] is True
    assert all(gate["passed"] for gate in report["gates"].values())
    assert report["test10_opened"] is False
    assert report["training_allowed"] is False


def test_valid_incomplete_fixture_writes_report_and_exits_one(tmp_path: Path) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    output = tmp_path / "out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 1
    report = json.loads((output / "readiness_report.json").read_text())
    assert report["production_promotion_ready"] is False
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["outputs"]["readiness_report.json"] == sha256_file(
        output / "readiness_report.json"
    )


def test_checksum_tamper_fails_closed_without_output(tmp_path: Path) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    payload = json.loads(config.read_text())
    payload["temporal"]["ledger"]["sha256"] = "0" * 64
    write_json(config, payload)
    output = tmp_path / "out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 2
    assert not output.exists()


def test_test10_path_is_rejected(tmp_path: Path) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    output = tmp_path / "test10-out"
    assert main(
        ["--config", str(config), "--repo-root", str(tmp_path), "--output", str(output)]
    ) == 2
    assert not output.exists()


def test_same_input_report_is_byte_deterministic(tmp_path: Path) -> None:
    config = make_fixture(tmp_path, connector_ready=False, enriched=False)
    out_a = tmp_path / "out-a"
    out_b = tmp_path / "out-b"
    args = ["--config", str(config), "--repo-root", str(tmp_path)]
    assert main([*args, "--output", str(out_a)]) == 1
    assert main([*args, "--output", str(out_b)]) == 1
    assert (out_a / "readiness_report.json").read_bytes() == (
        out_b / "readiness_report.json"
    ).read_bytes()
    assert (out_a / "manifest.json").read_bytes() == (
        out_b / "manifest.json"
    ).read_bytes()
