from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_track_integrity_review import TEMPLATE_PATH, build_package, group_window_rows
from detect_track_atom_boundaries import sha256_file
from evaluate_track_integrity_review import build_audit


def write_fixture(root: Path) -> tuple[Path, Path]:
    frames = root / "frames"
    frames.mkdir()
    rows = []
    for frame_idx in range(10, 17):
        image = np.full((240, 360, 3), 35 + frame_idx, dtype=np.uint8)
        assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)
    for tracklet_id, frame_indices in ((4, (10, 11, 14, 15)), (7, (12, 13, 14))):
        for frame_idx in frame_indices:
            rows.append(
                {
                    "shot_id": 0,
                    "tracklet_id": tracklet_id,
                    "video_frame_idx": frame_idx,
                    "x1": 110 + tracklet_id,
                    "y1": 35,
                    "x2": 190 + tracklet_id,
                    "y2": 220,
                    "team": "A" if tracklet_id == 4 else "B",
                }
            )
    tracklets = root / "tracklets.jsonl"
    tracklets.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return tracklets, frames


def test_package_is_blind_complete_and_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, frames = write_fixture(root)
        first, second = root / "first", root / "second"
        first_manifest = build_package(tracklets, frames, first, 10, 15)
        second_manifest = build_package(tracklets, frames, second, 10, 15)
        assert first_manifest["review_cases"] == 2
        assert first_manifest["inputs"]["review_template"]["sha256"] == sha256_file(
            TEMPLATE_PATH
        )
        assert first_manifest["raw_tracks_in_window"] == 2
        assert first_manifest["binding_sha256"] == second_manifest["binding_sha256"]
        for name in ("index.html", "review_items.json", "private_manifest.jsonl", "manifest.json"):
            assert (first / name).read_bytes() == (second / name).read_bytes()
        first_crops = sorted((first / "sequences").rglob("*.jpg"))
        second_crops = sorted((second / "sequences").rglob("*.jpg"))
        assert len(first_crops) == len(second_crops) == 7
        assert [path.relative_to(first).as_posix() for path in first_crops] == [
            path.relative_to(second).as_posix() for path in second_crops
        ]
        assert [path.read_bytes() for path in first_crops] == [
            path.read_bytes() for path in second_crops
        ]

        page = (first / "index.html").read_text(encoding="utf-8")
        public = (first / "review_items.json").read_text(encoding="utf-8")
        private = (first / "private_manifest.jsonl").read_text(encoding="utf-8")
        assert "0:4" not in page and "0:7" not in page
        assert "tracklet_key" not in page and "source_frame_idx" not in page
        assert "目标明确换人" in page
        assert "框同时罩住多人" in page
        assert "默认每秒 1 帧" in page
        assert "const SPEEDS = [1,2,4]" in page
        assert "playing = true, speedIndex = 0" in page
        assert '"team"' not in page and '"team"' not in public
        assert "0:4" in private and "0:7" in private
        assert "pure_track" in page and "impure_track" in page
        assert "GAP BEFORE" not in public
        public_rows = json.loads(public)
        assert any(
            evidence["gap_before"]
            for row in public_rows
            for evidence in row["evidence"]
        )


def test_duplicate_track_frame_fails_closed() -> None:
    rows = [
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 2},
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 2},
    ]
    try:
        group_window_rows(rows, 1, 3)
    except ValueError as error:
        assert "duplicate raw-track observation" in str(error)
    else:
        raise AssertionError("duplicate raw-track observation was accepted")


def test_review_import_is_bound_and_provisional() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, frames = write_fixture(root)
        package = root / "package"
        manifest = build_package(tracklets, frames, package, 10, 15)
        items = json.loads((package / "review_items.json").read_text(encoding="utf-8"))
        decisions = root / "decisions.jsonl"
        labels = ("pure_track", "impure_track")
        decisions.write_text(
            "".join(
                json.dumps(
                    {
                        "schema_version": 1,
                        "review_id": item["review_id"],
                        "review_order": item["review_order"],
                        "label": label,
                        "source_binding_sha256": manifest["binding_sha256"],
                        "review_seconds": 2,
                    }
                )
                + "\n"
                for item, label in zip(items, labels)
            ),
            encoding="utf-8",
        )
        result = build_audit(package, decisions, root / "result")
        assert result["summary"]["reviewed_raw_tracks"] == 2
        assert result["summary"]["pure_tracks"] == 1
        assert result["summary"]["impure_tracks"] == 1
        report = json.loads(
            (root / "result" / "track_integrity_audit.json").read_text(
                encoding="utf-8"
            )
        )
        assert report["gold_eligible"] is False
        assert report["training_allowed"] is False
        assert report["summary"]["detector_boundary_recall"] is None


def test_review_import_rejects_tampered_evidence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, frames = write_fixture(root)
        package = root / "package"
        manifest = build_package(tracklets, frames, package, 10, 15)
        items = json.loads((package / "review_items.json").read_text(encoding="utf-8"))
        decisions = root / "decisions.jsonl"
        decisions.write_text(
            "".join(
                json.dumps(
                    {
                        "review_id": item["review_id"],
                        "review_order": item["review_order"],
                        "label": "pure_track",
                        "source_binding_sha256": manifest["binding_sha256"],
                    }
                )
                + "\n"
                for item in items
            ),
            encoding="utf-8",
        )
        first_evidence = package / items[0]["evidence"][0]["path"]
        first_evidence.write_bytes(first_evidence.read_bytes() + b"tampered")
        try:
            build_audit(package, decisions, root / "result")
        except ValueError as error:
            assert "evidence tree checksum mismatch" in str(error)
        else:
            raise AssertionError("tampered review evidence was accepted")


if __name__ == "__main__":
    test_package_is_blind_complete_and_deterministic()
    test_duplicate_track_frame_fails_closed()
    test_review_import_is_bound_and_provisional()
    test_review_import_rejects_tampered_evidence()
    print("OK: 4 whole-track integrity review tests passed")
