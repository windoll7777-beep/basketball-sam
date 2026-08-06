from __future__ import annotations

import json
from pathlib import Path

import pytest

from courtstate.experiments.hota_eval.track_atoms.build_jersey_number_gt_review import build_gt_review


def _make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    crops = tmp_path / "crops-root" / "testX" / "jersey" / "crops"
    crops.mkdir(parents=True)
    (crops / "a.jpg").write_bytes(b"\xff\xd8\xff")  # content irrelevant
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps({
        "items": [
            {"file": "a.jpg", "game": "testX", "version": "jersey", "gt": 25, "note": "n"},
            {"file": "a.jpg", "game": "testX", "version": "jersey", "gt": None},
        ]
    }), encoding="utf-8")
    return candidates, tmp_path / "crops-root"


def test_build_writes_items_and_relative_paths(tmp_path: Path) -> None:
    candidates, crops_root = _make_fixture(tmp_path)
    output = tmp_path / "out" / "page.html"
    summary = build_gt_review(candidates=candidates, output=output, crops_root=crops_root)
    assert summary["items"] == 2 and summary["suggestions"] == 2
    html = output.read_text(encoding="utf-8")
    assert "__ITEMS__" not in html and "__SUGGEST__" not in html
    assert '"game": "testX"' in html
    # image path must resolve relative to the output directory
    rel = "../crops-root/testX/jersey/crops/a.jpg"
    assert rel in html
    assert (output.parent / rel).resolve() == (crops_root / "testX/jersey/crops/a.jpg").resolve()


def test_build_refuses_existing_output(tmp_path: Path) -> None:
    candidates, crops_root = _make_fixture(tmp_path)
    output = tmp_path / "out" / "page.html"
    build_gt_review(candidates=candidates, output=output, crops_root=crops_root)
    with pytest.raises(FileExistsError):
        build_gt_review(candidates=candidates, output=output, crops_root=crops_root)


def test_build_fails_closed_on_missing_crop(tmp_path: Path) -> None:
    candidates, crops_root = _make_fixture(tmp_path)
    spec = json.loads(candidates.read_text(encoding="utf-8"))
    spec["items"][0]["file"] = "ghost.jpg"
    candidates.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        build_gt_review(candidates=candidates, output=tmp_path / "o.html", crops_root=crops_root)
