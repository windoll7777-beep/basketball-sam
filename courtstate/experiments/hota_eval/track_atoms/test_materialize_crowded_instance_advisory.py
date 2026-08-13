import json
from pathlib import Path

import numpy as np
import pytest

from materialize_crowded_instance_advisory import CrowdedInstanceAdvisoryError, materialize


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    seed = tmp_path / "seed"
    (seed / "masks").mkdir(parents=True)
    mask = np.zeros((8, 10), dtype=bool)
    mask[2:6, 3:9] = True
    np.savez_compressed(seed / "masks" / "case.npz", f0_mask1=mask)
    item = {
        "annotation_kind": "owner_reviewed_auto_visible_mask_seed",
        "anonymous_local_id": "case-person-1",
        "candidate_id": "case",
        "category": "player",
        "game": "test3",
        "instance_gold": False,
        "mask_archive": "masks/case.npz",
        "mask_key": "f0_mask1",
        "source_frame": 7,
        "training_eligible": False,
    }
    (seed / "annotation_items.jsonl").write_text(json.dumps(item) + "\n")
    (seed / "manifest.json").write_text(json.dumps({
        "advisory_only": True,
        "annotation_kind": "owner_reviewed_auto_visible_mask_seed",
        "evaluation_allowed": False,
        "instance_gold": False,
        "instance_masks": 1,
        "production_change_allowed": False,
        "test10_opened": False,
        "training_allowed": False,
    }))
    events = tmp_path / "source_events.jsonl"
    events.write_text(json.dumps({"candidate_id": "case", "identity_decision": "unassigned", "tracklet_id": 11}) + "\n")
    return seed, events


def test_materializes_unknown_visible_bbox(tmp_path: Path) -> None:
    rows, result = materialize(*_fixture(tmp_path))
    assert rows[0]["visible_bbox_xyxy"] == [3, 2, 9, 6]
    assert rows[0]["identity_status"] == "unknown"
    assert rows[0]["identity_id"] is None
    assert rows[0]["source_tracklet_id"] == 11
    assert result["summary"] == {"events": 1, "frames": 1, "identity_unknown_instances": 1, "instance_gold": False}


def test_rejects_training_enabled_seed(tmp_path: Path) -> None:
    seed, events = _fixture(tmp_path)
    manifest = json.loads((seed / "manifest.json").read_text())
    manifest["training_allowed"] = True
    (seed / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CrowdedInstanceAdvisoryError, match="safety mismatch"):
        materialize(seed, events)


def test_rejects_empty_mask(tmp_path: Path) -> None:
    seed, events = _fixture(tmp_path)
    np.savez_compressed(seed / "masks" / "case.npz", f0_mask1=np.zeros((8, 10), dtype=bool))
    with pytest.raises(CrowdedInstanceAdvisoryError, match="invalid visible mask"):
        materialize(seed, events)
