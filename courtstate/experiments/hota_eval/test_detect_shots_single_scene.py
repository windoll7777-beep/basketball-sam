from __future__ import annotations

import sys
import types
from pathlib import Path

import detect_shots


class _FakeDuration:
    def get_frames(self) -> int:
        return 101


class _FakeVideo:
    duration = _FakeDuration()
    frame_rate = 25.0


class _FakeSceneManager:
    def add_detector(self, detector: object) -> None:
        pass

    def detect_scenes(self, video: object) -> None:
        pass

    def get_scene_list(self) -> list:
        return []


def _install_fake_scenedetect(monkeypatch) -> None:
    module = types.ModuleType("scenedetect")
    module.open_video = lambda path: _FakeVideo()
    module.SceneManager = _FakeSceneManager
    module.ContentDetector = lambda threshold, min_scene_len: object()
    monkeypatch.setitem(sys.modules, "scenedetect", module)


def test_detect_scenes_empty_scene_list_covers_whole_video(monkeypatch, tmp_path: Path) -> None:
    _install_fake_scenedetect(monkeypatch)
    assert detect_shots.detect_scenes(tmp_path / "clip.mp4") == [(0, 100)]
