"""Tests for keeping video-frame and association-frame coordinates separate."""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

sys.modules.setdefault("cv2", types.ModuleType("cv2"))
sys.modules.setdefault("numpy", types.ModuleType("numpy"))
sys.path.insert(0, str(Path(__file__).parent))

from sam_reid_dataset import load_rows


def t_clip_frame_selects_video_rows_without_rewriting_source_frame() -> None:
    rows = [
        {"frame_idx": 1038, "clip_frame": 0, "shot_id": 1, "cls": "player"},
        {"frame_idx": 1039, "clip_frame": 1, "shot_id": 1, "cls": "player"},
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "tracklets.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        selected = load_rows(path, 0, 1, "clip_frame")
    assert list(selected) == [0]
    assert selected[0][0]["frame_idx"] == 1038


def t_invalid_frame_key_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "tracklets.jsonl"
        path.write_text("")
        try:
            load_rows(path, 0, 1, "source_frame")
        except ValueError as error:
            assert "unsupported frame key" in str(error)
        else:
            raise AssertionError("invalid frame key was accepted")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
