from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_simple_atom_review import (
    TEMPLATE_PATH,
    build_package,
    load_review_events,
    select_context,
)
from detect_track_atom_boundaries import sha256_file


def write_fixture(root: Path) -> tuple[Path, list[Path], Path]:
    frames = root / "frames"
    frames.mkdir()
    rows = []
    for frame_idx in range(1, 9):
        image = np.full((180, 260, 3), 30 + frame_idx * 8, dtype=np.uint8)
        assert cv2.imwrite(str(frames / f"f{frame_idx:06d}.jpg"), image)
        rows.append(
            {
                "frame_idx": frame_idx,
                "tracklet_key": "0:1",
                "box_key": f"t:0:1:{frame_idx}",
                "x1": 80,
                "y1": 30,
                "x2": 150,
                "y2": 165,
            }
        )
    tracklets = root / "tracklets.json"
    tracklets.write_text(json.dumps(rows), encoding="utf-8")
    gap = root / "gap.json"
    gap.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "tracklet_key": "0:1",
                        "left_frame": 3,
                        "right_frame": 5,
                        "label": "same_identity",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    contiguous = root / "contiguous.json"
    contiguous.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "tracklet_key": "0:1",
                        "split_after_frame": 5,
                        "left_stable_frame": 5,
                        "right_stable_frame": 6,
                        "label": "different_identity",
                        "evidence": "private first-review note",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return tracklets, [gap, contiguous], frames


def test_events_and_contexts_are_normalized() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, ledgers, _ = write_fixture(root)
        events = load_review_events(ledgers)
        assert [event["event_kind"] for event in events] == [
            "gap_boundary",
            "contiguous_boundary",
        ]
        grouped = {"0:1": json.loads(tracklets.read_text(encoding="utf-8"))}
        left, right = select_context(events[0], grouped, 2)
        assert [row["frame_idx"] for row in left] == [2, 3]
        assert [row["frame_idx"] for row in right] == [5, 6]


def test_package_is_blind_and_deterministic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, ledgers, frames = write_fixture(root)
        first = root / "first"
        second = root / "second"
        first_manifest = build_package(tracklets, ledgers, frames, first, 2)
        second_manifest = build_package(tracklets, ledgers, frames, second, 2)
        assert first_manifest["review_cases"] == 2
        assert first_manifest["binding_sha256"] == second_manifest["binding_sha256"]
        assert first_manifest["inputs"]["review_template"]["sha256"] == sha256_file(
            TEMPLATE_PATH
        )
        for name in (
            "index.html",
            "review_items.json",
            "private_manifest.jsonl",
            "manifest.json",
        ):
            assert (first / name).read_bytes() == (second / name).read_bytes()

        page = (first / "index.html").read_text(encoding="utf-8")
        public_rows = json.loads(
            (first / "review_items.json").read_text(encoding="utf-8")
        )
        private = (first / "private_manifest.jsonl").read_text(encoding="utf-8")
        assert all(
            set(row) == {"review_id", "review_order", "evidence"} for row in public_rows
        )
        assert "0:1" not in page
        assert "source_frame_idx" not in page
        assert "private first-review note" not in page
        assert "private first-review note" in private
        assert "same_identity" in private and "different_identity" in private
        assert all(
            "_f" not in item["path"] for row in public_rows for item in row["evidence"]
        )
        assert "__REVIEW_ITEMS_JSON__" not in page
        assert "撤销上次" in page
        assert "function undoLast()" in page
        assert "框同时罩住多人" in page
        assert "框归属不清 / 看不清" in page


def test_conflicting_duplicate_source_labels_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = []
        for index, label in enumerate(("same_identity", "different_identity")):
            path = root / f"ledger-{index}.json"
            path.write_text(
                json.dumps(
                    {
                        "events": [
                            {
                                "tracklet_key": "0:1",
                                "left_frame": 3,
                                "right_frame": 5,
                                "label": label,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            paths.append(path)
        try:
            load_review_events(paths)
        except ValueError as error:
            assert "conflicting source labels" in str(error)
        else:
            raise AssertionError("conflicting duplicate labels were accepted")


def test_candidate_only_accepts_frozen_detector_reports() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracklets, _, frames = write_fixture(root)
        gap = root / "gap-report.json"
        gap.write_text(
            json.dumps(
                {
                    "events": [
                        {
                            "tracklet_key": "0:1",
                            "left_frame": 3,
                            "right_frame": 5,
                            "boundary_candidate": True,
                        },
                        {
                            "tracklet_key": "0:1",
                            "left_frame": 4,
                            "right_frame": 6,
                            "boundary_candidate": False,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        contiguous = root / "continuous-report.json"
        contiguous.write_text(
            json.dumps(
                {
                    "candidates": [
                        {
                            "tracklet_key": "0:1",
                            "split_after_frame": 5,
                            "left_stable_frame": 5,
                            "right_stable_frame": 6,
                            "boundary_candidate": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        output = root / "candidate-package"
        manifest = build_package(
            tracklets,
            [gap, contiguous],
            frames,
            output,
            2,
            candidate_only=True,
        )
        assert manifest["candidate_only"] is True
        assert manifest["review_cases"] == 2
        private_rows = [
            json.loads(line)
            for line in (output / "private_manifest.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert {row["event_kind"] for row in private_rows} == {
            "gap_boundary",
            "contiguous_boundary",
        }


def test_candidate_only_requires_explicit_event_markers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "unmarked-events.json"
        path.write_text(
            json.dumps(
                {"events": [{"tracklet_key": "0:1", "left_frame": 3, "right_frame": 5}]}
            ),
            encoding="utf-8",
        )
        try:
            load_review_events([path], candidate_only=True)
        except ValueError as error:
            assert "require boundary_candidate markers" in str(error)
        else:
            raise AssertionError("candidate-only mode accepted an unmarked event")


if __name__ == "__main__":
    test_events_and_contexts_are_normalized()
    test_package_is_blind_and_deterministic()
    test_conflicting_duplicate_source_labels_fail_closed()
    test_candidate_only_accepts_frozen_detector_reports()
    test_candidate_only_requires_explicit_event_markers()
    print("OK: 5 simple atom-review tests passed")
