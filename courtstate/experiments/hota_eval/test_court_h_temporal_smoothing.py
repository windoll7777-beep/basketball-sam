from __future__ import annotations

import json
import os

import pytest

from court_h_temporal_smoothing import (
    H_INTERPOLATED,
    H_SAMPLED,
    apply_h,
    effect_points,
    smooth_shot_homographies,
)
from court_project_tracklets import h_smooth_params, select_h


def translation_h(tx: float, ty: float = 0.0) -> list[list[float]]:
    """平移单应:court cm 参考点整体移动 (tx, ty) 像素,便于合成异常帧。"""

    return [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]]


def samples(shifts: list[float | None], start: int = 100) -> list[dict]:
    return [
        {
            "frame_idx": start + index,
            "n_keypoints": 20 if shift is not None else 0,
            "H": None if shift is None else translation_h(shift),
        }
        for index, shift in enumerate(shifts)
    ]


def test_clean_sequence_matches_consensus() -> None:
    result = smooth_shot_homographies(samples([10.0, 10.5, 9.5, 10.2, 9.8, 10.1]))
    assert result["status"] == "smoothed"
    assert result["n_outliers"] == 0
    assert result["n_interpolated"] == 0
    assert all(frame["h_source"] == H_SAMPLED for frame in result["frames"])
    # 无异常时逐元素中位数共识不被拉动
    assert result["consensus_h"][0][2] == pytest.approx(10.05, abs=1e-9)


def test_single_outlier_is_rejected_and_interpolated() -> None:
    # 第 4 帧 H 爆掉:400px 级跳变(对应实测 100-400cm 单帧 H 抖)
    result = smooth_shot_homographies(
        samples([10.0, 10.2, 9.8, 410.0, 10.1, 9.9, 10.0])
    )
    assert result["n_outliers"] == 1
    assert result["n_interpolated"] == 1
    frames = {frame["frame_idx"]: frame for frame in result["frames"]}
    outlier = frames[103]
    assert outlier["h_source"] == H_INTERPOLATED
    assert outlier["source_frame_idx"] == 102  # 时间最近有效帧
    assert outlier["H"] == translation_h(9.8)
    assert outlier["displacement_px"] == pytest.approx(400.05, abs=0.2)
    # 共识不被 400px 外推拉爆(均值判据会被拉到 ~67px)
    assert result["consensus_h"][0][2] == pytest.approx(10.0, abs=0.2)
    assert frames[102]["h_source"] == H_SAMPLED


def test_consecutive_failures_use_nearest_valid() -> None:
    result = smooth_shot_homographies(
        samples([10.0, 10.1, None, None, None, 9.9, 10.2])
    )
    assert result["n_valid"] == 4
    assert result["n_interpolated"] == 3
    frames = {frame["frame_idx"]: frame for frame in result["frames"]}
    assert frames[102]["h_source"] == H_INTERPOLATED
    assert frames[102]["source_frame_idx"] == 101  # 距 101 为 1,距 105 为 3
    assert frames[104]["source_frame_idx"] == 105
    # 等距时取更早帧,保证确定性
    assert frames[103]["source_frame_idx"] == 101
    assert frames[102]["displacement_px"] is None  # 估计失败,无位移判据


def test_insufficient_valid_falls_back_closed() -> None:
    result = smooth_shot_homographies(
        samples([10.0, None, None, 10.1, None, None]), min_valid=3
    )
    assert result["status"] == "fallback_insufficient_valid"
    assert result["frames"] == []
    assert result["consensus_h"] is None
    assert result["threshold_px"] is None
    assert result["n_valid"] == 2
    # 调用方回退到代表 H 行为,provenance 标注 representative_fallback
    h_value, h_source = select_h(
        {"H": translation_h(10.0), "keyframes": [], "smoothing": result}, 107
    )
    assert h_value == translation_h(10.0)
    assert h_source == "representative_fallback"


def test_invalid_params_fail_closed() -> None:
    for kwargs in (
        {"mad_factor": 0.0},
        {"min_displacement_px": -1.0},
        {"min_valid": 1},
    ):
        with pytest.raises(ValueError):
            smooth_shot_homographies(samples([10.0, 10.1, 9.9]), **kwargs)
    with pytest.raises(ValueError):
        smooth_shot_homographies(
            [{"frame_idx": 1, "H": [[1.0, 0.0], [0.0, 1.0]]}]
        )


def test_default_select_h_is_byte_compatible() -> None:
    keyframes = [
        {"frame_idx": 100, "n_keypoints": 18, "H": translation_h(1.0)},
        {"frame_idx": 120, "n_keypoints": 22, "H": translation_h(2.0)},
        {"frame_idx": 140, "n_keypoints": 20, "H": translation_h(3.0)},
    ]
    h_info = {"H": translation_h(2.0), "keyframes": keyframes}
    for frame_value in (99, 100, 109, 110, 111, 130, 141):
        # 旧内联语义:keyframes 非空取最近帧 H,否则代表 H
        legacy = min(
            keyframes, key=lambda item: abs(item["frame_idx"] - frame_value)
        )["H"]
        h_value, h_source = select_h(h_info, frame_value)
        assert h_value == legacy
        assert h_source is None  # 默认路径不写 provenance 字段
    h_value, h_source = select_h({"H": translation_h(7.0), "keyframes": []}, 105)
    assert h_value == translation_h(7.0)
    assert h_source is None


def test_smoothing_select_h_provenance() -> None:
    result = smooth_shot_homographies(samples([10.0, 10.1, 400.0, 9.9, 10.0]))
    h_info = {"H": translation_h(10.0), "keyframes": [], "smoothing": result}
    h_value, h_source = select_h(h_info, 100)
    assert h_source == H_SAMPLED
    h_value, h_source = select_h(h_info, 102)
    assert h_source == H_INTERPOLATED
    assert h_value == translation_h(10.1)  # 最近有效帧 101
    # 行间帧取时间最近的平滑帧
    _, h_source = select_h(h_info, 103)
    assert h_source == H_SAMPLED


def test_env_param_parsing_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in tuple(os.environ):
        if key.startswith("CP_H_SMOOTH"):
            monkeypatch.delenv(key)
    params = h_smooth_params()
    assert params == {
        "enabled": False,
        "samples": 15,
        "min_valid": 3,
        "mad_factor": 6.0,
        "min_displacement_px": 8.0,
    }
    monkeypatch.setenv("CP_H_SMOOTH_SAMPLES", "21")
    monkeypatch.setenv("CP_H_SMOOTH_MIN_VALID", "4")
    monkeypatch.setenv("CP_H_SMOOTH_MAD_FACTOR", "5.5")
    monkeypatch.setenv("CP_H_SMOOTH_MIN_PX", "12.5")
    params = h_smooth_params()
    assert params["samples"] == 21
    assert params["min_valid"] == 4
    assert params["mad_factor"] == 5.5
    assert params["min_displacement_px"] == 12.5
    monkeypatch.setenv("CP_H_SMOOTH_MAD_FACTOR", "not-a-float")
    with pytest.raises(ValueError, match="CP_H_SMOOTH"):
        h_smooth_params()
    monkeypatch.setenv("CP_H_SMOOTH_MAD_FACTOR", "-2")
    with pytest.raises(ValueError):
        h_smooth_params()
    monkeypatch.setenv("CP_H_SMOOTH_MAD_FACTOR", "6.0")
    monkeypatch.setenv("CP_H_SMOOTH_MIN_VALID", "1")
    with pytest.raises(ValueError):
        h_smooth_params()


def test_double_run_byte_identical() -> None:
    data = samples([10.0, None, 9.8, 400.0, 10.1, None, 9.9, 10.2, 380.0])
    first = smooth_shot_homographies(data)
    second = smooth_shot_homographies(data)
    assert (
        json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    )


def test_effect_points_and_apply_h() -> None:
    points = effect_points(translation_h(5.0, 7.0))
    assert points[0] == (5.0, 7.0)
    assert apply_h(translation_h(0.0), (1400.0, 750.0)) == (1400.0, 750.0)
    with pytest.raises(ValueError):
        apply_h([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], (1.0, 1.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
