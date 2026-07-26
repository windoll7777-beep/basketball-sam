from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from build_box_gt_package import dataset_id, package_frame_name


def test_frame_name_matches_ui_padding_contract() -> None:
    assert package_frame_name(7) == "f0007.jpg"
    assert package_frame_name(150) == "f0150.jpg"
    assert package_frame_name(12345) == "f12345.jpg"


def test_negative_frame_is_rejected() -> None:
    try:
        package_frame_name(-1)
    except ValueError as error:
        assert "non-negative" in str(error)
    else:
        raise AssertionError("negative frame index was accepted")


def test_dataset_id_is_stable_and_content_bound() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prefill = root / "prefill.json"
        identities = root / "identities.json"
        prefill.write_text('[{"frame_idx":1,"gid":1}]')
        identities.write_text('[{"gid":1}]')
        first = dataset_id(prefill, identities)
        assert first == dataset_id(prefill, identities)
        assert len(first) == 16

        identities.write_text('[{"gid":2}]')
        assert dataset_id(prefill, identities) != first


def test_minimal_package_normalizes_frames_and_replaces_all_markers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        frames = root / "frames"
        frames.mkdir()
        (frames / "f000150.jpg").write_bytes(b"test-jpeg-payload")
        prefill = root / "prefill.json"
        identities = root / "identities.json"
        empty = root / "empty.json"
        prefill.write_text(
            '[{"frame_idx":150,"gid":1,"x1":1,"y1":2,"x2":3,"y2":4}]',
            encoding="utf-8",
        )
        identities.write_text('[{"gid":1,"team":"unknown"}]', encoding="utf-8")
        empty.write_text("[]", encoding="utf-8")
        tags = root / "tags.json"
        tags.write_text("{}", encoding="utf-8")
        thumbs = root / "thumbs"
        thumbs.mkdir()
        output = root / "package"

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("build_box_gt_package.py")),
                "--frames-dir", str(frames),
                "--prefill", str(prefill),
                "--identities", str(identities),
                "--det-candidates", str(empty),
                "--gid-thumbs", str(empty),
                "--thumbs-dir", str(thumbs),
                "--gid-tags", str(tags),
                "--out", str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        html = (output / "index.html").read_text(encoding="utf-8")
        assert (output / "frames" / "f0150.jpg").exists()
        assert "__DATASET_ID_JSON__" not in html
        assert re.search(r"__[A-Z_]+_JSON__", html) is None
        assert f'const DATASET_ID = "{dataset_id(prefill, identities)}"' in html
        assert "const NS = 'boxgt:v3:' + DATASET_ID + ':'" in html


if __name__ == "__main__":
    test_frame_name_matches_ui_padding_contract()
    test_negative_frame_is_rejected()
    test_dataset_id_is_stable_and_content_bound()
    test_minimal_package_normalizes_frames_and_replaces_all_markers()
    print("OK: 4 box-GT package tests passed")
