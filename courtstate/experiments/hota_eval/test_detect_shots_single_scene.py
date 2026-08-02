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


class _FakeTimecode:
    def __init__(self, frames: int) -> None:
        self._frames = frames

    def get_frames(self) -> int:
        return self._frames


class _FakeSceneManagerWithCuts(_FakeSceneManager):
    def get_scene_list(self) -> list:
        return [(_FakeTimecode(-1), _FakeTimecode(263)), (_FakeTimecode(263), _FakeTimecode(300))]


def test_detect_scenes_negative_start_clamped(monkeypatch, tmp_path: Path) -> None:
    _install_fake_scenedetect(monkeypatch)
    module = sys.modules["scenedetect"]

    class _Video300:
        class duration:
            @staticmethod
            def get_frames() -> int:
                return 300

        frame_rate = 25.0

    module.open_video = lambda path: _Video300()
    module.SceneManager = _FakeSceneManagerWithCuts
    module.ContentDetector = lambda threshold, min_scene_len: object()
    assert detect_shots.detect_scenes(tmp_path / "clip.mp4") == [(0, 262), (263, 299)]
