from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from build_adjudication_review import (
    build_adjudication_package,
    load_atom_obj_ids,
    render_evidence,
    resolve_obj_id,
)
from detect_track_atom_boundaries import sha256_file

KEYPOINTS = [[100.0 + index * 5, 100.0 + index * 8] for index in range(17)]


def test_render_evidence_brightens_torso_and_is_deterministic() -> None:
    image = np.full((200, 300, 3), 120, dtype=np.uint8)
    first = render_evidence(
        image,
        box=[80, 60, 220, 190],
        keypoints=KEYPOINTS,
        torso_color=[10.0, 20.0, 200.0, 255.0],
        badge="OBS 1/2",
    )
    second = render_evidence(
        image,
        box=[80, 60, 220, 190],
        keypoints=KEYPOINTS,
        torso_color=[10.0, 20.0, 200.0, 255.0],
        badge="OBS 1/2",
    )
    assert np.array_equal(first, second)
    torso = first[168, 142]  # inside torso quad (shoulder/hip keypoints)
    background = first[190, 10]
    assert torso[0] > background[0] or torso[1] > background[1] or torso[2] > background[2]
    assert background[0] < 120  # dimmed


def test_render_evidence_rejects_bad_keypoints() -> None:
    image = np.full((50, 50, 3), 0, dtype=np.uint8)
    with pytest.raises(ValueError, match="17"):
        render_evidence(
            image, box=[0, 0, 10, 10], keypoints=[[0, 0]], torso_color=None, badge="x"
        )


def test_resolve_obj_id(tmp_path: Path) -> None:
    rows = [
        {"obj_id": 19, "parent_track_atom_id": "integrity-root-x", "track_atom_id": "purity-segment-y"},
        {"obj_id": 19, "parent_track_atom_id": "integrity-root-x", "track_atom_id": "purity-segment-z"},
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    mapping = load_atom_obj_ids([path])
    assert mapping == {"integrity-root-x": 19, "purity-segment-y": 19, "purity-segment-z": 19}
    assert resolve_obj_id("1:35", mapping) == 35
    assert resolve_obj_id("integrity-root-x", mapping) == 19
    with pytest.raises(ValueError, match="cannot resolve"):
        resolve_obj_id("purity-segment-unknown", mapping)


def _fixture_package(root: Path) -> dict:
    frames = root / "frames"
    frames.mkdir()
    for frame_idx in (331, 332):
        cv2.imwrite(
            str(frames / f"f{frame_idx:06d}.jpg"),
            np.full((120, 200, 3), 90, dtype=np.uint8),
        )
    pose = root / "pose.jsonl"
    pose.write_text(
        "".join(
            json.dumps(
                {
                    "box": [20, 20, 80, 110],
                    "frame_idx": frame_idx,
                    "obj_id": 19,
                    "pose": {"keypoints": KEYPOINTS, "torso_color": [1.0, 2.0, 3.0, 255.0]},
                }
            )
            + "\n"
            for frame_idx in (331, 332)
        ),
        encoding="utf-8",
    )
    package = root / "packages" / "review-whole-track-v1"
    package.mkdir(parents=True)
    (package / "private_manifest.jsonl").write_text(
        json.dumps(
            {
                "evidence": [
                    {"gap_before": False, "order": 1, "source_frame_idx": 331},
                    {"gap_before": True, "order": 2, "source_frame_idx": 332},
                ],
                "review_id": "integrity-q1",
                "review_order": 4,
                "tracklet_key": "1:19",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    reconciliation = root / "reconcile-dual-whole-track-v1"
    reconciliation.mkdir()
    (reconciliation / "disagreements.jsonl").write_text(
        json.dumps(
            {
                "first_label": "uncertain",
                "review_id": "integrity-q1",
                "review_order": 4,
                "second_label": "impure_track",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    template = root / "template.html"
    template.write_text(
        "binding=__ADJUDICATION_BINDING__ data=__ADJUDICATION_DATA__", encoding="utf-8"
    )
    return {
        "frames": frames,
        "pose": pose,
        "reconciliation": reconciliation,
        "template": template,
    }


def test_build_package_end_to_end(tmp_path: Path) -> None:
    fx = _fixture_package(tmp_path)
    output = tmp_path / "out"
    manifest = build_adjudication_package(
        reconciliation_dirs=[("whole-track", fx["reconciliation"])],
        review_packages=tmp_path / "packages",
        package_map={"whole-track": "review-whole-track-v1"},
        package_families={"whole-track": "integrity"},
        extra_questions=[],
        pose_path=fx["pose"],
        atom_tracklets=[],
        frames_dir=fx["frames"],
        template_path=fx["template"],
        output=output,
    )
    assert manifest["review_cases"] == 1
    items = json.loads((output / "review_items.json").read_text())
    assert items[0]["labels"] == ["pure_track", "impure_track", "uncertain"]
    assert items[0]["evidence"][1]["gap_before"] is True
    assert "tracklet" not in json.dumps(items)
    page = (output / "index.html").read_text()
    assert manifest["binding_sha256"] in page
    assert "integrity-q1" not in page  # 公开页不暴露原 review_id
    private = (output / "private_manifest.jsonl").read_text()
    assert "1:19" in private
    assert "first_label" not in private  # 任何一方标签都不进包
    image = cv2.imread(str(output / "sequences" / "adjudication-01" / "observation_0001.jpg"))
    assert image is not None and image.shape == (120, 200, 3)
    # 重复构建字节一致
    output2 = tmp_path / "out2"
    build_adjudication_package(
        reconciliation_dirs=[("whole-track", fx["reconciliation"])],
        review_packages=tmp_path / "packages",
        package_map={"whole-track": "review-whole-track-v1"},
        package_families={"whole-track": "integrity"},
        extra_questions=[],
        pose_path=fx["pose"],
        atom_tracklets=[],
        frames_dir=fx["frames"],
        template_path=fx["template"],
        output=output2,
    )
    assert sha256_file(output / "review_items.json") == sha256_file(
        output2 / "review_items.json"
    )
    assert sha256_file(output / "index.html") == sha256_file(output2 / "index.html")
