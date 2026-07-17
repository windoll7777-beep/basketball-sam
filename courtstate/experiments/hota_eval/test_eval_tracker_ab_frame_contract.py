"""Tests for global-source to local-clip TrackEval frame conversion."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from eval_tracker_ab import tracks_to_mot_player


def write_rows(directory: Path, rows: list[dict]) -> Path:
    path = directory / "tracks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def player(frame_idx: int, obj_id: int, clip_frame: int | None = None) -> dict:
    row = {
        "frame_idx": frame_idx,
        "obj_id": obj_id,
        "cls": "player",
        "x1": 10,
        "y1": 20,
        "x2": 30,
        "y2": 60,
    }
    if clip_frame is not None:
        row["clip_frame"] = clip_frame
    return row


def t_clip_frame_takes_precedence_over_global_source_frame() -> None:
    with tempfile.TemporaryDirectory() as raw_directory:
        path = write_rows(Path(raw_directory), [player(1038, 7, clip_frame=0)])
        rows = tracks_to_mot_player(path)
    assert rows[0].startswith("1,7,")


def t_legacy_frame_idx_and_combined_offset_are_preserved() -> None:
    with tempfile.TemporaryDirectory() as raw_directory:
        path = write_rows(Path(raw_directory), [player(0, 7)])
        rows = tracks_to_mot_player(path, offset=100)
    assert rows[0].startswith("101,7,")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        try:
            test()
            print(f"[OK] {test.__name__}", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {test.__name__}: {error}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
