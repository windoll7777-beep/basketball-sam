"""Unit tests for build_role_hard_sample_review (path B e2e)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from build_role_hard_sample_review import (
    HardSampleBuildError,
    build_hard_sample_package,
)
from detect_track_atom_boundaries import sha256_file


def _config(repo_root: Path, game: str, video: Path, tracklets: Path, ranges: list) -> Path:
    cfg = {
        "schema_version": 1,
        "competition": "CBA",
        "test10_opened": False,
        "review_tier": "owner_single_review",
        "production_promotion_allowed": False,
        "games": [
            {
                "game": game,
                "video": str(video),
                "production_tracklets": {
                    "path": str(tracklets),
                    "sha256": sha256_file(tracklets),
                },
                "manual_frame_ranges": ranges,
            }
        ],
    }
    path = repo_root / "hard_sample_config.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _make_tracklets(repo_root: Path, frames_per_tracklet: dict[int, list[int]]) -> Path:
    rows = []
    for tid, frames in frames_per_tracklet.items():
        for f in frames:
            rows.append(
                {
                    "tracklet_id": str(tid),
                    "frame_idx": str(f),
                    "cls": "player",
                    "x1": "100", "y1": "100", "x2": "160", "y2": "260",
                }
            )
    path = repo_root / "tracklets.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture()
def test11_env(tmp_path: Path) -> tuple[Path, Path]:
    video = Path.home() / "Downloads" / "test11.mp4"
    if not video.is_file():
        pytest.skip("test11.mp4 not available locally")
    tracklets = _make_tracklets(tmp_path, {1: list(range(0, 20)), 2: list(range(5, 15))})
    config = _config(tmp_path, "test11", video, tracklets, [[0, 10]])
    return tmp_path, config


def test_build_hard_sample_package_e2e(test11_env: tuple[Path, Path]) -> None:
    repo, config = test11_env
    out = repo / "hard-out"
    manifest = build_hard_sample_package(
        config_path=config, repo_root=repo, output=out, reviewer="owner_review_a"
    )
    assert manifest["competition"] == "CBA"
    assert manifest["advisory_only"] is True
    assert manifest["gold_eligible"] is False
    assert manifest["test10_opened"] is False
    assert manifest["review_tier"] == "owner_single_review"
    # Two tracklets (1, 2) intersect range [0,10] -> two picks.
    assert manifest["review_cases"] == 2
    items = json.loads((out / "review_items.json").read_text("utf-8"))
    for item in items:
        crop = out / item["public_evidence"]["crop_path"]
        assert crop.is_file()
    # No identity-anchoring leak in the public page.
    public_text = (out / "review_items.json").read_text("utf-8")
    for forbidden in (
        "test11", re.compile(r'"\d+:\d+"'), "frame_idx",
        re.compile(r'"team":\s*"[AB]"'), "tracklet_id", "jersey",
    ):
        assert not re.search(forbidden, public_text), f"leaked: {forbidden}"
    # Private rows bind source-frame + crop checksums.
    private = [
        json.loads(line)
        for line in (out / "private_manifest.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert len(private) == 2
    for row in private:
        assert len(row["source_frame_sha256"]) == 64
        assert len(row["crop_sha256"]) == 64


def test_build_hard_sample_rejects_test10_video(tmp_path: Path) -> None:
    video = Path("/tmp/test10.mp4")
    tracklets = _make_tracklets(tmp_path, {1: [0, 1]})
    config = _config(tmp_path, "test10", video, tracklets, [[0, 1]])
    with pytest.raises(HardSampleBuildError, match="sealed test10"):
        build_hard_sample_package(
            config_path=config, repo_root=tmp_path, output=tmp_path / "bad", reviewer="x"
        )


def test_build_hard_sample_rejects_existing_output(test11_env: tuple[Path, Path]) -> None:
    repo, config = test11_env
    out = repo / "hard-out"
    build_hard_sample_package(
        config_path=config, repo_root=repo, output=out, reviewer="owner_review_a"
    )
    with pytest.raises(FileExistsError):
        build_hard_sample_package(
            config_path=config, repo_root=repo, output=out, reviewer="owner_review_a"
        )
