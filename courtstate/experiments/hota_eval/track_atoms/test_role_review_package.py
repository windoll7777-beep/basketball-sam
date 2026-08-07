"""Unit tests for build_role_review_package / validate_role_review_submission.

Covers the role Gold review contract: checksum binding, leak-free public page,
fail-closed on tamper / test10 / overwrite / illegal label, determinism, and
honest preservation of unanswered items as ``unknown``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from build_role_review_package import RoleReviewError, build_role_review_package
from validate_role_review_submission import (
    RoleReviewValidationError,
    validate_submission,
)

TRACK_ATOMS = Path(__file__).parent


def _make_gold_package(repo_root: Path, game: str = "test_fake") -> Path:
    package = repo_root / f"gold-{game}-fake" / "components-gold-v1"
    package.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "frame_idx": "10",
            "shot_id": "0",
            "cls": "player",
            "score": "0.9",
            "source_tracklet_key": "0:1",
            "tracklet_id": "1",
            "identity_component_id": "comp-1",
            "review_tier": "independent_dual_review",
            "x1": "10", "y1": "10", "x2": "60", "y2": "210",  # height 200 (standard)
        },
        {
            "frame_idx": "11",
            "shot_id": "0",
            "cls": "player",
            "score": "0.8",
            "source_tracklet_key": "0:1",
            "tracklet_id": "1",
            "identity_component_id": "comp-1",
            "review_tier": "independent_dual_review",
            "x1": "10", "y1": "10", "x2": "40", "y2": "120",  # height 110 (small)
        },
    ]
    component_path = package / "component_tracklets.jsonl"
    component_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    from detect_track_atom_boundaries import sha256_file

    manifest = {
        "schema_version": 1,
        "review_tier": "independent_dual_review",
        "outputs": {
            "component_tracklets.jsonl": sha256_file(component_path),
        },
    }
    (package / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return package


def _make_simultaneous_package(repo_root: Path, game: str = "test_fake") -> Path:
    """A minimal simultaneous benchmark package whose samples match Gold bboxes.

    Generates real (decodable) JPEG frames so ``write_evidence_crop`` can read
    them, and samples whose ``(frame_idx, bbox)`` join the Gold observations.
    """
    import cv2
    import numpy as np
    from detect_track_atom_boundaries import sha256_file

    package = repo_root / f"sim-{game}-fake"
    frames_dir = package / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        {"frame_idx": 10, "bbox": [10, 10, 60, 210]},
        {"frame_idx": 11, "bbox": [10, 10, 40, 120]},
    ]
    sample_rows = []
    for sample in samples:
        frame_idx = sample["frame_idx"]
        frame_path = frames_dir / f"f{frame_idx:06d}.jpg"
        # 720x1280 grey frame, decodable by cv2.
        img = np.full((720, 1280, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(frame_path), img)
        sample_rows.append(
            {
                "sample_id": f"cba-fake::component-sample-{frame_idx}",
                "frame_idx": frame_idx,
                "bbox": sample["bbox"],
                "frame_path": f"frames/f{frame_idx:06d}.jpg",
                "frame_sha256": sha256_file(frame_path),
                "frame_size": [1280, 720],
                "game_id": f"cba-{game}",
                "source_tracklet_id": str(1000 + frame_idx),
                "detection_score": "0.9",
            }
        )
    samples_path = package / "samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps(r) + "\n" for r in sample_rows), encoding="utf-8"
    )
    manifest = {
        "schema_version": 1,
        "competition": "CBA",
        "review_tier": "provisional_single_review",
        "outputs": {"samples.jsonl": sha256_file(samples_path)},
    }
    (package / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return package
    package = repo_root / f"gold-{game}-fake" / "components-gold-v1"
    package.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "frame_idx": "10",
            "shot_id": "0",
            "cls": "player",
            "score": "0.9",
            "source_tracklet_key": "0:1",
            "tracklet_id": "1",
            "identity_component_id": "comp-1",
            "review_tier": "independent_dual_review",
            "x1": "10", "y1": "10", "x2": "60", "y2": "210",  # height 200 (standard)
        },
        {
            "frame_idx": "11",
            "shot_id": "0",
            "cls": "player",
            "score": "0.8",
            "source_tracklet_key": "0:1",
            "tracklet_id": "1",
            "identity_component_id": "comp-1",
            "review_tier": "independent_dual_review",
            "x1": "10", "y1": "10", "x2": "40", "y2": "120",  # height 110 (small)
        },
    ]
    component_path = package / "component_tracklets.jsonl"
    component_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    from detect_track_atom_boundaries import sha256_file

    manifest = {
        "schema_version": 1,
        "review_tier": "independent_dual_review",
        "outputs": {
            "component_tracklets.jsonl": sha256_file(component_path),
        },
    }
    (package / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return package


def _make_team_file(repo_root: Path, game: str = "test_fake") -> Path:
    path = repo_root / f"team-{game}.jsonl"
    path.write_text(
        json.dumps({"frame_idx": "10", "tracklet_id": "1", "team": "A"}) + "\n",
        encoding="utf-8",
    )
    return path


def _make_feature_file(repo_root: Path) -> Path:
    path = repo_root / "det-feats-fake.jsonl"
    path.write_text(
        json.dumps({"sample_id": "cba-fake::component-sample-1", "frame_idx": 10})
        + "\n",
        encoding="utf-8",
    )
    return path


def _make_config(
    repo_root: Path,
    gold_config_path: Path,
    gold_package: Path,
    simultaneous_package: Path,
) -> Path:
    from detect_track_atom_boundaries import sha256_file

    team_path = _make_team_file(repo_root)
    feature_path = _make_feature_file(repo_root)
    config = {
        "schema_version": 1,
        "competition": "CBA",
        "test10_opened": False,
        "review_tier": "owner_single_review",
        "production_promotion_allowed": False,
        "gold_config": {
            "path": str(gold_config_path),
            "sha256": sha256_file(gold_config_path),
        },
        "review_template": {
            "path": str(TRACK_ATOMS / "role_review_template.html"),
            "sha256": sha256_file(TRACK_ATOMS / "role_review_template.html"),
        },
        "games": [
            {
                "game": "test_fake",
                "gold_package": str(gold_package),
                "gold_manifest_sha256": sha256_file(gold_package / "manifest.json"),
                "team_evidence": {"path": str(team_path), "sha256": sha256_file(team_path)},
                "deterministic_features": {
                    "path": str(feature_path),
                    "sha256": sha256_file(feature_path),
                },
                "simultaneous_manifest": {
                    "path": str(simultaneous_package / "manifest.json"),
                    "sha256": sha256_file(simultaneous_package / "manifest.json"),
                },
            }
        ],
        "parameters": {"per_stratum": 2, "seed": 0},
    }
    path = repo_root / "role_review_config.json"
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _make_gold_config(repo_root: Path, gold_package: Path) -> Path:
    from detect_track_atom_boundaries import sha256_file

    config = {
        "schema_version": 1,
        "test10_opened": False,
        "gold_games": [
            {
                "game": "test_fake",
                "package": str(gold_package),
                "manifest_sha256": sha256_file(gold_package / "manifest.json"),
                "expected": {"components": 1, "observations": 2},
            }
        ],
    }
    path = repo_root / "gold_config.json"
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    gold_package = _make_gold_package(tmp_path)
    simultaneous_package = _make_simultaneous_package(tmp_path)
    gold_config = _make_gold_config(tmp_path, gold_package)
    _make_config(tmp_path, gold_config, gold_package, simultaneous_package)
    return tmp_path


def test_build_creates_leak_free_package(repo: Path) -> None:
    out = repo / "role-out"
    manifest = build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=out,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    assert manifest["competition"] == "CBA"
    assert manifest["advisory_only"] is True
    assert manifest["gold_eligible"] is False
    assert manifest["test10_opened"] is False
    assert manifest["review_tier"] == "owner_single_review"
    assert manifest["review_cases"] >= 1

    public_text = (out / "review_items.json").read_text("utf-8")
    # Public page must not leak identity-anchoring fields.
    for forbidden in (
        "test_fake", "0:1", "comp-1", "outputs/", ".jsonl", "frame_idx",
        re.compile(r'"team":\s*"[AB]"'), "jersey", "number",
    ):
        assert not re.search(forbidden, public_text), f"leaked: {forbidden}"


def test_build_materializes_crops_with_checksum_bound_frames(repo: Path) -> None:
    out = repo / "role-out"
    manifest = build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=out,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    items = json.loads((out / "review_items.json").read_text("utf-8"))
    assert manifest["review_cases"] >= 1
    # Every annotatable item must carry a crop the reviewer can see.
    for item in items:
        assert "crop_path" in item["public_evidence"]
        crop = out / item["public_evidence"]["crop_path"]
        assert crop.is_file(), f"crop missing: {crop}"
    # private manifest must bind crop + source frame checksums.
    private = [
        json.loads(line)
        for line in (out / "private_manifest.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert len(private) == len(items)
    for row in private:
        assert len(row["crop_sha256"]) == 64
        assert len(row["source_frame_sha256"]) == 64
        assert row["bbox"] == [10, 10, 60, 210] or row["bbox"] == [10, 10, 40, 120]
    # coverage must report how many observations were materializable.
    assert manifest["coverage"]["test_fake"]["materialized_for_crop"] == 2


def test_build_rejects_tampered_source_frame(repo: Path) -> None:
    out = repo / "role-out"
    build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=out,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    # Corrupt one materialized frame so its checksum no longer matches the
    # simultaneous manifest.  A second build must fail closed, not guess a crop.
    sim_pkg = json.loads((repo / "role_review_config.json").read_text("utf-8"))[
        "games"
    ][0]["simultaneous_manifest"]["path"]
    frame = Path(sim_pkg).parent / "frames" / "f000010.jpg"
    frame.write_bytes(frame.read_bytes() + b"\x00")
    with pytest.raises(RoleReviewError, match="source frame"):
        build_role_review_package(
            config_path=repo / "role_review_config.json",
            repo_root=repo,
            output=repo / "bad-out",
            reviewer="owner_review_a",
            per_stratum=2,
            seed=0,
        )


def test_build_rejects_existing_output(repo: Path) -> None:
    out = repo / "role-out"
    build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=out,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    with pytest.raises(FileExistsError):
        build_role_review_package(
            config_path=repo / "role_review_config.json",
            repo_root=repo,
            output=out,
            reviewer="owner_review_a",
            per_stratum=2,
            seed=0,
        )


def test_build_is_deterministic(repo: Path) -> None:
    manifest_a = build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=repo / "out-a",
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    manifest_b = build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=repo / "out-b",
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    assert manifest_a == manifest_b
    from detect_track_atom_boundaries import sha256_file

    for name in ("review_items.json", "private_manifest.jsonl", "index.html"):
        assert sha256_file(repo / "out-a" / name) == sha256_file(repo / "out-b" / name)


def test_build_rejects_sealed_test10_in_config(repo: Path) -> None:
    config_path = repo / "role_review_config.json"
    config = json.loads(config_path.read_text("utf-8"))
    config["games"][0]["game"] = "test10"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RoleReviewError, match="sealed test10"):
        build_role_review_package(
            config_path=config_path,
            repo_root=repo,
            output=repo / "bad-out",
            reviewer="owner_review_a",
            per_stratum=2,
            seed=0,
        )


def test_build_rejects_non_cba_competition(repo: Path) -> None:
    config_path = repo / "role_review_config.json"
    config = json.loads(config_path.read_text("utf-8"))
    config["competition"] = "NBA"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RoleReviewError, match="competition"):
        build_role_review_package(
            config_path=config_path,
            repo_root=repo,
            output=repo / "bad-out",
            reviewer="owner_review_a",
            per_stratum=2,
            seed=0,
        )


def test_build_rejects_tampered_gold_checksum(repo: Path) -> None:
    # Corrupt the Gold component file so its checksum no longer matches.
    gold_pkg = json.loads((repo / "role_review_config.json").read_text("utf-8"))[
        "games"
    ][0]["gold_package"]
    component = Path(gold_pkg) / "component_tracklets.jsonl"
    component.write_text(component.read_text("utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RoleReviewError, match="Gold package"):
        build_role_review_package(
            config_path=repo / "role_review_config.json",
            repo_root=repo,
            output=repo / "bad-out",
            reviewer="owner_review_a",
            per_stratum=2,
            seed=0,
        )


def test_validate_accepts_legal_submission_and_keeps_unanswered_unknown(repo: Path) -> None:
    package = repo / "role-out"
    build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=package,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    items = json.loads((package / "review_items.json").read_text("utf-8"))
    ids = [item["review_id"] for item in items]
    answers = {ids[0]: {"role": "non_player_candidate", "subtype": "referee"}}
    # leave the rest unanswered
    decisions = repo / "decisions.json"
    manifest = json.loads((package / "manifest.json").read_text("utf-8"))
    decisions.write_text(
        json.dumps({"reviewer": "x", "binding": manifest["binding_sha256"], "answers": answers}),
        encoding="utf-8",
    )
    out = repo / "validation-out"
    result = validate_submission(package=package, decisions_path=decisions, output=out)
    assert result["gold_eligible"] is False
    assert result["summary"]["review_cases"] == len(ids)
    assert result["summary"]["answered"] == 1
    assert result["summary"]["unanswered"] == len(ids) - 1
    # Unanswered must be preserved as unknown, never dropped.
    unknowns = [v for v in result["decisions"].values() if v["role"] == "unknown"]
    assert len(unknowns) == len(ids) - 1


def test_validate_rejects_illegal_label(repo: Path) -> None:
    package = repo / "role-out"
    build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=package,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    items = json.loads((package / "review_items.json").read_text("utf-8"))
    answers = {items[0]["review_id"]: {"role": "referee"}}  # illegal label
    manifest = json.loads((package / "manifest.json").read_text("utf-8"))
    decisions = repo / "decisions.json"
    decisions.write_text(
        json.dumps({"reviewer": "x", "binding": manifest["binding_sha256"], "answers": answers}),
        encoding="utf-8",
    )
    with pytest.raises(RoleReviewValidationError, match="illegal"):
        validate_submission(
            package=package,
            decisions_path=decisions,
            output=repo / "bad-validation",
        )


def test_validate_rejects_wrong_binding(repo: Path) -> None:
    package = repo / "role-out"
    build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=package,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    decisions = repo / "decisions.json"
    decisions.write_text(
        json.dumps({"reviewer": "x", "binding": "0" * 64, "answers": {}}),
        encoding="utf-8",
    )
    with pytest.raises(RoleReviewValidationError, match="binding"):
        validate_submission(
            package=package,
            decisions_path=decisions,
            output=repo / "bad-validation",
        )
