"""Tests for the handcrafted re-id backend vectorization and fragmentation metric."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HOTA_EVAL_DIR = Path(__file__).resolve().parent.parent
if str(HOTA_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(HOTA_EVAL_DIR))

from handcrafted_reid_backend import (  # noqa: E402
    COLOR_FIELDS,
    FEATURE_DIM,
    PROP_FIELDS,
    vectorize_features,
)
from eval_tracklet_fragmentation import FragError, fragmentation_report  # noqa: E402


def test_vectorize_full_features() -> None:
    features = {
        "shoe_lab": [100.0, 127.5, 0.0],
        "face_lab": [50.0, 127.5, 255.0],
        "knee_lab_l": [0.0, 0.0, 0.0],
        "knee_lab_r": [25.0, 10.0, 20.0],
        "skin_lab": [60.0, 130.0, 140.0],
        "upperarm_lab": [70.0, 150.0, 160.0],
        "prop_arm_torso": 1.5,
        "prop_shoulder_torso": 0.5,
        "prop_hip_shoulder": 0.75,
        "prop_leg_torso": 9.0,  # 超 cap → 截断为 1.0
    }
    vector = vectorize_features(features)
    assert vector.shape == (FEATURE_DIM,)
    # shoe: L 100/100=1, a 127.5/255=0.5, b 0, valid=1
    assert vector[:4].tolist() == [1.0, 0.5, 0.0, 1.0]
    # 全组 validity 位都为 1
    assert vector[3 :: 4][: len(COLOR_FIELDS)].tolist() == [1.0] * len(COLOR_FIELDS)
    prop_base = len(COLOR_FIELDS) * 4
    assert vector[prop_base] == pytest.approx(0.5)  # 1.5/3
    assert vector[prop_base + 6] == pytest.approx(1.0)  # 9.0 cap 后 3/3
    assert vector[prop_base + 1] == 1.0


def test_vectorize_missing_features_zero_with_flag() -> None:
    vector = vectorize_features({})
    assert vector.shape == (FEATURE_DIM,)
    assert float(vector.sum()) == 0.0  # 全缺 → 全零(validity 位也是 0)
    # 部分缺失:有的组有值,缺的组连 validity 都是 0
    partial = vectorize_features({"shoe_lab": [50.0, 128.0, 130.0]})
    assert partial[3] == 1.0
    assert partial[7] == 0.0  # face validity
    assert partial[4:7].sum() == 0.0


def _trk(frame: int, tid: int, x: int = 0) -> dict:
    return {"frame_idx": frame, "tracklet_id": tid,
            "x1": x, "y1": 0, "x2": x + 10, "y2": 20}


def _comp(frame: int, cid: str, x: int = 0) -> dict:
    return {"frame_idx": frame, "identity_component_id": cid,
            "x1": x, "y1": 0, "x2": x + 10, "y2": 20}


def test_fragmentation_ideal_case() -> None:
    tracklets = [_trk(f, 1) for f in range(10)] + [_trk(f, 2, x=50) for f in range(5)]
    components = [_comp(f, "comp-a") for f in range(10)] + [
        _comp(f, "comp-b", x=50) for f in range(5)
    ]
    report = fragmentation_report(tracklets, components)
    assert report["tracklets"]["total"] == 2
    assert report["tracklets"]["garbage_le_2_frames"] == 0
    frag = report["component_fragmentation"]
    assert frag["fragmented_components"] == 0
    assert frag["mean_tracklets_per_component"] == 1.0
    assert frag["mean_majority_share"] == 1.0
    assert report["tracklet_purity"]["impure_tracklets_spanning_2plus_components"] == 0
    assert report["gold_join"]["joined"] == 15


def test_fragmentation_split_and_switch() -> None:
    # comp-a 被拆成 tracklet 1(6 帧)和 2(4 帧);tracklet 3 吞并 comp-b+comp-c。
    tracklets = (
        [_trk(f, 1) for f in range(6)]
        + [_trk(f + 6, 2) for f in range(4)]
        + [_trk(f, 3, x=50) for f in range(4)]
        + [_trk(99, 9, x=90)]  # 1 帧垃圾轨
    )
    components = (
        [_comp(f, "comp-a") for f in range(10)]
        + [_comp(f, "comp-b", x=50) for f in range(2)]
        + [_comp(f + 2, "comp-c", x=50) for f in range(2)]
    )
    report = fragmentation_report(tracklets, components)
    assert report["tracklets"]["total"] == 4
    assert report["tracklets"]["garbage_le_2_frames"] == 1
    frag = report["component_fragmentation"]
    assert frag["fragmented_components"] == 1  # comp-a 拆成 2 条
    detail = frag["fragmented_detail"][0]
    assert detail["component_id"] == "comp-a"
    assert detail["tracklets"] == 2
    assert detail["majority_share"] == pytest.approx(0.6)
    # tracklet 3 横跨 comp-b 和 comp-c → 不纯(吞并换号)
    assert report["tracklet_purity"]["impure_tracklets_spanning_2plus_components"] == 1


def test_fragmentation_rejects_empty() -> None:
    with pytest.raises(FragError):
        fragmentation_report([], [_comp(0, "comp-a")])
    with pytest.raises(FragError):
        fragmentation_report([_trk(0, 1)], [])


def test_fallback_unit_vector_deterministic() -> None:
    from handcrafted_reid_backend import fallback_unit_vector

    crop = np.random.default_rng(21).integers(0, 255, size=(20, 10, 3), dtype=np.uint8)
    a = fallback_unit_vector(crop)
    b = fallback_unit_vector(crop.copy())
    assert np.array_equal(a, b)  # 同内容同向量
    assert np.linalg.norm(a) == pytest.approx(1.0)
    other = fallback_unit_vector(np.zeros((20, 10, 3), dtype=np.uint8))
    assert not np.array_equal(a, other)
    # 与任何向量余弦有界(单位向量),且不等于任何"全零保守"语义——它只是不炸
    assert abs(float(a @ other)) < 1.0


def test_fragmentation_tolerant_join() -> None:
    # tracklet 框与组件框差 2px(KF 平滑):容差内唯一候选 → join 成功;
    # 同帧两个候选都在容差内 → 不唯一,拒 join(不乱猜)。
    tracklets = [_trk(0, 1, x=2), _trk(1, 1, x=2)]
    components = [_comp(0, "comp-a", x=0), _comp(1, "comp-a", x=0)]
    report = fragmentation_report(tracklets, components)
    assert report["gold_join"]["joined"] == 2
    assert report["gold_join"]["fuzzy_joined"] == 2

    ambiguous = [_trk(0, 1, x=1), _trk(0, 2, x=3)]
    report = fragmentation_report(ambiguous, [_comp(0, "comp-a", x=0)])
    assert report["gold_join"]["joined"] == 0

    # 容差关闭 → 只有精确 join
    report = fragmentation_report(
        tracklets, components, join_l1_tolerance=0
    )
    assert report["gold_join"]["joined"] == 0
