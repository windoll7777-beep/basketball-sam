"""Unit tests for verify_role_review_package (pre-annotation self-check)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from build_role_review_package import build_role_review_package
from verify_role_review_package import (
    RoleReviewVerifyError,
    expected_crop_width,
    verify_package,
)

# Reuse the role review package fixtures (gold/simultaneous/config builders).
from test_role_review_package import _make_gold_package, _make_simultaneous_package  # noqa: E402
from detect_track_atom_boundaries import sha256_file  # noqa: E402


def _build_repo(tmp_path: Path) -> Path:
    from test_role_review_package import _make_config, _make_gold_config

    gold_package = _make_gold_package(tmp_path)
    simultaneous_package = _make_simultaneous_package(tmp_path)
    gold_config = _make_gold_config(tmp_path, gold_package)
    _make_config(tmp_path, gold_config, gold_package, simultaneous_package)
    return tmp_path


def _build_package(repo: Path) -> Path:
    package = repo / "role-out"
    build_role_review_package(
        config_path=repo / "role_review_config.json",
        repo_root=repo,
        output=package,
        reviewer="owner_review_a",
        per_stratum=2,
        seed=0,
    )
    return package


def test_expected_crop_width_matches_builder(tmp_path: Path) -> None:
    # Build a real package and confirm expected_crop_width reproduces the
    # builder's actual crop width for every item (within 1px rounding).
    repo = _build_repo(tmp_path)
    package = _build_package(repo)
    private = [
        json.loads(line)
        for line in (package / "private_manifest.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    for row in private:
        bbox = tuple(int(v) for v in row["bbox"])
        frame = cv2.imread(row["source_frame_path"])
        expected = expected_crop_width(bbox, frame.shape[:2])
        crop = cv2.imread(str(package / row["crop_path"]))
        assert abs(crop.shape[1] - expected) <= 1, (
            f"width mismatch for {row['review_id']}: crop={crop.shape[1]} expected={expected}"
        )


def test_verify_passes_on_fresh_package(tmp_path: Path) -> None:
    repo = _build_repo(tmp_path)
    package = _build_package(repo)
    result = verify_package(package)
    assert result["annotation_ready"] is True
    assert result["crops_verified"] == result["review_cases"]
    assert result["test10_opened"] is False
    assert result["leaks_detected"] is None


def test_verify_fails_when_crop_pixels_changed(tmp_path: Path) -> None:
    repo = _build_repo(tmp_path)
    package = _build_package(repo)
    crop = next((package / "crops").iterdir())
    img = cv2.imread(str(crop))
    img[0, 0] = (0, 0, 255)  # alter one pixel
    cv2.imwrite(str(crop), img)
    with pytest.raises(RoleReviewVerifyError, match="crop checksum"):
        verify_package(package)


def test_verify_fails_when_source_frame_checksum_drifts(tmp_path: Path) -> None:
    repo = _build_repo(tmp_path)
    package = _build_package(repo)
    private = [
        json.loads(line)
        for line in (package / "private_manifest.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    frame = Path(private[0]["source_frame_path"])
    frame.write_bytes(frame.read_bytes() + b"\x00")
    with pytest.raises(RoleReviewVerifyError, match="source frame checksum"):
        verify_package(package)


def test_verify_fails_when_public_private_not_one_to_one(tmp_path: Path) -> None:
    repo = _build_repo(tmp_path)
    package = _build_package(repo)
    items = json.loads((package / "review_items.json").read_text("utf-8"))
    # Inject a brand-new review_id absent from the private manifest.
    bogus = dict(items[0])
    bogus["review_id"] = "role-fabricated0001"
    items.append(bogus)
    (package / "review_items.json").write_text(json.dumps(items), encoding="utf-8")
    # Re-bind the declared checksum so the verifier reaches the 1:1 check.
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["outputs"]["review_items.json"] = sha256_file(package / "review_items.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(RoleReviewVerifyError, match="1:1"):
        verify_package(package)


def test_verify_fails_when_review_items_leak_a_game_name(tmp_path: Path) -> None:
    repo = _build_repo(tmp_path)
    package = _build_package(repo)
    items = json.loads((package / "review_items.json").read_text("utf-8"))
    items[0]["public_evidence"]["leaked_game"] = "test3"
    (package / "review_items.json").write_text(json.dumps(items), encoding="utf-8")
    # Re-bind the declared checksum so the verifier proceeds to the leak scan
    # instead of stopping at the output-checksum gate.
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["outputs"]["review_items.json"] = sha256_file(package / "review_items.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(RoleReviewVerifyError, match="leak"):
        verify_package(package)
