"""Tests for the frozen HOTA clip-to-tracklet adapter."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build_reid_effect_clip_tracklets import convert_clip, parse_clip_spec


class ClipTrackletAdapterTest(unittest.TestCase):
    def write_clip(self, directory: Path, frames: list[dict]) -> Path:
        path = directory / "clip.json"
        payload = {"start_frame": 10, "end_frame": 10 + len(frames) - 1, "frames": frames}
        path.write_text(json.dumps(payload))
        return path

    def test_convert_preserves_global_and_clip_frames(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            path = self.write_clip(
                directory,
                [
                    {
                        "frame_idx": 10,
                        "clip_frame": 0,
                        "rows": [{"obj_id": 7, "team": "A", "x1": 1, "y1": 2, "x2": 11, "y2": 22}],
                    },
                    {
                        "frame_idx": 11,
                        "clip_frame": 1,
                        "rows": [{"obj_id": 7, "team": "A", "x1": 2, "y1": 3, "x2": 12, "y2": 23}],
                    },
                ],
            )
            rows, stats = convert_clip("clip1", 3, path)

        self.assertEqual([row["frame_idx"] for row in rows], [10, 11])
        self.assertEqual([row["clip_frame"] for row in rows], [0, 1])
        self.assertTrue(all(row["shot_id"] == 3 and row["tracklet_id"] == 7 for row in rows))
        self.assertTrue(all(row["court_region"] == "unknown" for row in rows))
        self.assertTrue(all(row["team_id"] == row["team"] == "A" for row in rows))
        self.assertTrue(stats["requires_court_region_enrichment"])
        self.assertEqual(stats["tracklets"], 1)

    def test_duplicate_object_in_frame_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            source = {"obj_id": 7, "team": "A", "x1": 1, "y1": 2, "x2": 11, "y2": 22}
            path = self.write_clip(
                directory,
                [{"frame_idx": 10, "clip_frame": 0, "rows": [source, dict(source)]}],
            )
            with self.assertRaisesRegex(ValueError, "duplicate object"):
                convert_clip("clip1", 1, path)

    def test_clip_spec_requires_safe_name_and_path(self) -> None:
        self.assertEqual(parse_clip_spec("clip-1=/tmp/a.json"), ("clip-1", Path("/tmp/a.json")))
        with self.assertRaises(ValueError):
            parse_clip_spec("../clip=/tmp/a.json")
        with self.assertRaises(ValueError):
            parse_clip_spec("clip-only")


if __name__ == "__main__":
    unittest.main()
