from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import train_part_guided_identity as train_mod
from part_guided_patches import (
    FLIP_SWAPS,
    POSITIONS,
    anchor_points,
    crop_patches,
    flip_patches,
)
from train_part_guided_identity import (
    PartGuidedEncoder,
    TrainError,
    augment,
    load_bound_cache,
    sha256_file,
    supcon_loss,
    train,
)


def _keypoints() -> list[list[float]]:
    """直立于 200x400 画面中央的合成 17 关键点人形。"""
    kps = [[None, None]] * 17
    kps[0] = [100, 60]    # nose
    kps[1] = [95, 55]     # l_eye
    kps[2] = [105, 55]    # r_eye
    kps[3] = [90, 60]     # l_ear
    kps[4] = [110, 60]    # r_ear
    kps[5] = [80, 100]    # l_sho
    kps[6] = [120, 100]   # r_sho
    kps[7] = [70, 140]    # l_elb
    kps[8] = [130, 140]   # r_elb
    kps[9] = [65, 180]    # l_wri
    kps[10] = [135, 180]  # r_wri
    kps[11] = [85, 200]   # l_hip
    kps[12] = [115, 200]  # r_hip
    kps[13] = [88, 280]   # l_knee
    kps[14] = [112, 280]  # r_knee
    kps[15] = [90, 360]   # l_ank
    kps[16] = [110, 360]  # r_ank
    return kps


def test_anchor_points_formulas() -> None:
    anchors = anchor_points(_keypoints(), (400, 200))
    # 鞋位 = 脚踝沿小腿方向外推 0.22:l_ank (90,360), l_knee (88,280)
    shoe = anchors["shoe_l"]
    assert shoe[0] == pytest.approx(90 + (90 - 88) * 0.22)
    assert shoe[1] == pytest.approx(360 + (360 - 280) * 0.22)
    assert shoe[2] == 5
    assert anchors["knee_l"] == (88, 280, 5)
    # 头带在头部中心上方,面部在下方
    assert anchors["headband"][1] < anchors["face"][1]
    # 上臂 = 肩肘中点
    upperarm = anchors["upperarm_l"]
    assert upperarm[0] == pytest.approx(75)
    assert upperarm[1] == pytest.approx(120)
    # 小臂 = 肘腕中点
    forearm = anchors["forearm_r"]
    assert forearm[0] == pytest.approx(132.5)
    assert forearm[1] == pytest.approx(160)
    assert set(anchors) == set(POSITIONS)
    assert all(a is not None for a in anchors.values())


def test_anchor_points_missing_keypoints() -> None:
    kps = _keypoints()
    kps[15] = [None, None]  # l_ank 缺失 → shoe_l 不可用
    kps[1] = [None, None]
    kps[2] = [None, None]
    kps[3] = [None, None]
    kps[4] = [None, None]  # 头部只剩鼻子 → face/headband 不可用(<3 点)
    anchors = anchor_points(kps, (400, 200))
    assert anchors["shoe_l"] is None
    assert anchors["shoe_r"] is not None
    assert anchors["face"] is None
    assert anchors["headband"] is None
    with pytest.raises(ValueError, match="17 keypoints"):
        anchor_points([[1, 2]] * 5, (400, 200))


def test_crop_patches_mask_and_bounds() -> None:
    image = np.random.default_rng(0).integers(
        0, 255, size=(400, 200, 3), dtype=np.uint8
    )
    patches, mask = crop_patches(image, _keypoints(), 32)
    assert patches.shape == (len(POSITIONS), 32, 32, 3)
    assert mask.sum() == len(POSITIONS)

    kps = _keypoints()
    kps[13] = [1, 1]  # 出界(小于 MIN_KP_MARGIN) → knee_l mask=0
    patches, mask = crop_patches(image, kps, 32)
    assert mask[POSITIONS.index("knee_l")] == 0.0
    assert patches[POSITIONS.index("knee_l")].sum() == 0


def test_flip_patches_swaps_left_right() -> None:
    patches = np.arange(10 * 4 * 4 * 3, dtype=np.uint8).reshape(10, 4, 4, 3)
    mask = np.ones(10, dtype=np.float32)
    mask[POSITIONS.index("knee_l")] = 0.0
    flipped, flipped_mask = flip_patches(patches, mask)
    li, ri = POSITIONS.index("shoe_l"), POSITIONS.index("shoe_r")
    # 位置互换且图像水平翻转
    assert np.array_equal(flipped[li], patches[ri][:, ::-1, :])
    assert np.array_equal(flipped[ri], patches[li][:, ::-1, :])
    assert flipped_mask[POSITIONS.index("knee_r")] == 0.0
    assert flipped_mask[POSITIONS.index("knee_l")] == 1.0
    # face/headband 不换位置但仍翻转
    fi = POSITIONS.index("face")
    assert np.array_equal(flipped[fi], patches[fi][:, ::-1, :])
    for left, right in FLIP_SWAPS.items():
        assert POSITIONS.index(left) != POSITIONS.index(right)


def test_encoder_shapes_and_budget() -> None:
    model = PartGuidedEncoder(width=32, embed_dim=64).eval()
    params = sum(p.numel() for p in model.parameters())
    assert params < 2_000_000
    patches = torch.rand(3, len(POSITIONS), 3, 32, 32)
    mask = torch.ones(3, len(POSITIONS))
    mask[0, POSITIONS.index("face")] = 0.0
    with torch.no_grad():
        per_position, frame = model(patches, mask)
    assert per_position.shape == (3, len(POSITIONS), 64)
    assert frame.shape == (3, 64)
    norms = frame.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-4)
    # 全 mask=0 的帧走确定回退,输出仍有限
    with torch.no_grad():
        _, fallback = model(patches, torch.zeros(3, len(POSITIONS)))
    assert torch.isfinite(fallback).all()


def test_supcon_loss_separation() -> None:
    rng = np.random.default_rng(1)
    # 两类各 4 条,类内紧、类间远:loss 应显著低于随机打乱标签。
    a = torch.tensor(rng.normal([1.0, 0.0], 0.01, size=(4, 2)), dtype=torch.float32)
    b = torch.tensor(rng.normal([-1.0, 0.0], 0.01, size=(4, 2)), dtype=torch.float32)
    embeddings = torch.nn.functional.normalize(torch.cat([a, b]), dim=-1)
    labels = torch.tensor([0] * 4 + [1] * 4)
    good = supcon_loss(embeddings, labels, 0.1)
    shuffled = supcon_loss(embeddings, torch.tensor([0, 1] * 4), 0.1)
    assert good < shuffled
    # 4 负例时完全分离的下界 ≈ log(3+4·e^-20) ≈ 1.099
    assert good < 1.2
    # 每个组件只 1 帧(无正例):loss 有限且不崩
    single = supcon_loss(embeddings, torch.arange(8), 0.1)
    assert torch.isfinite(single)


def test_augment_contract() -> None:
    rng = np.random.default_rng(3)
    patches = np.random.default_rng(2).integers(
        0, 255, size=(10, 36, 36, 3), dtype=np.uint8
    )
    mask = np.ones(10, dtype=np.float32)
    out, out_mask = augment(patches, mask, 32, rng)
    assert out.shape == (10, 32, 32, 3)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0
    assert out_mask.shape == (10,)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _tiny_cache(root: Path) -> Path:
    cache = root / "cache"
    cache.mkdir()
    rng = np.random.default_rng(5)
    # 2 组件 × 4 帧:组件内 patch 相似,组件间不同。
    blocks = []
    masks = []
    index = []
    for comp, base in (("comp-a", 30), ("comp-b", 220)):
        for frame in range(4):
            block = np.clip(
                rng.normal(base, 5, size=(10, 36, 36, 3)), 0, 255
            ).astype(np.uint8)
            blocks.append(block)
            masks.append(np.ones(10, dtype=np.float32))
            index.append(
                {
                    "frame_idx": frame,
                    "game_id": "game-a",
                    "identity_component_id": comp,
                    "sample_id": f"game-a::{comp}-{frame}",
                    "source_team": "A",
                    "valid_positions": 10,
                }
            )
    np.savez(cache / "patches.npz", patches=np.stack(blocks), mask=np.stack(masks))
    with (cache / "index.jsonl").open("w", encoding="utf-8") as handle:
        for row in index:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(
        cache / "cache-manifest.json",
        {
            "cache_mode": "part_guided_patch_cache",
            "mode": "train",
            "outputs": {
                "index.jsonl": sha256_file(cache / "index.jsonl"),
                "patches.npz": sha256_file(cache / "patches.npz"),
            },
        },
    )
    return cache


def test_load_bound_cache_tamper(tmp_path: Path) -> None:
    cache = _tiny_cache(tmp_path)
    bound = load_bound_cache(cache)
    assert len(bound["index"]) == 8
    npz = cache / "patches.npz"
    arrays = dict(np.load(npz))
    arrays["mask"] = arrays["mask"] * 0.5
    np.savez(npz, **arrays)
    with pytest.raises(TrainError, match="checksum mismatch"):
        load_bound_cache(cache)


def test_train_tiny_end_to_end(tmp_path: Path) -> None:
    cache = _tiny_cache(tmp_path)
    args = Namespace(
        cache=cache,
        output=tmp_path / "run",
        device="cpu",
        epochs=3,
        lr=3e-4,
        weight_decay=1e-4,
        seed=7,
        size=32,
        width=8,
        embed_dim=16,
        temperature=0.1,
        batch_components=2,
        hard_negative_frac=0.0,
        distill_features=None,
        distill_teacher=None,
        distill_weight=0.0,
        samples_per_component=4,
    )
    manifest = train(args)
    assert manifest["summary"]["components"] == 2
    assert manifest["summary"]["samples"] == 8
    record = json.loads((args.output / "training-record.json").read_text())
    assert len(record["curve"]) == 4  # epoch 0 探针 + 3 个训练 epoch
    assert record["curve"][0]["train_loss"] is None
    assert record["data_binding"]["games"] == ["game-a"]
    for name, expected in manifest["outputs"].items():
        assert sha256_file(args.output / name) == expected


def _patch_cache_inputs(root: Path) -> dict:
    import cv2

    frames = root / "frames"
    frames.mkdir()
    image = np.random.default_rng(9).integers(
        0, 255, size=(400, 200, 3), dtype=np.uint8
    )
    for frame in (0, 1):
        cv2.imwrite(str(frames / f"f{frame:06d}.jpg"), image)
    samples = root / "samples.jsonl"
    with samples.open("w") as fh:
        for frame in (0, 1):
            fh.write(json.dumps({
                "bbox": [50, 40, 150, 380],
                "frame_idx": frame,
                "sample_id": f"game-a::sample-{frame}",
            }) + "\n")
    # frame0 全关键点(收录);frame1 只有双膝(2 个有效 patch → 剔除留痕)
    knee_only = [[None, None]] * 17
    knee_only[13] = [88, 280]
    knee_only[14] = [112, 280]
    pose = root / "pose.jsonl"
    with pose.open("w") as fh:
        for frame in (0, 1):
            kps = _keypoints() if frame == 0 else knee_only
            fh.write(json.dumps({
                "frame_idx": frame,
                "pose": {"keypoints": kps},
                "sample_id": f"game-a::sample-{frame}",
            }) + "\n")
    components = root / "components.jsonl"
    with components.open("w") as fh:
        for frame in (0, 1):
            fh.write(json.dumps({
                "frame_idx": frame,
                "identity_component_id": "comp-a",
                "source_team": "A",
                "x1": 50, "x2": 150, "y1": 40, "y2": 380,
            }) + "\n")
    spec = root / "spec.json"
    spec.write_text(json.dumps({
        "games": [{
            "components": str(components),
            "frames_dir": str(frames),
            "game_id": "game-a",
            "pose": str(pose),
            "samples": str(samples),
        }]
    }))
    return {"spec": spec, "output": root / "cache-out"}


def test_patch_cache_builder_happy_and_drop(tmp_path: Path) -> None:
    import numpy as np

    from build_part_guided_patch_cache import build_patch_cache

    fixture = _patch_cache_inputs(tmp_path)
    manifest = build_patch_cache(fixture["spec"], fixture["output"], 36, "train")
    assert manifest["summary"]["samples"] == 1
    assert manifest["summary"]["dropped_low_visibility"] == 1
    assert (
        manifest["dropped_samples"][0]["sample_id"] == "game-a::sample-1"
    )
    arrays = np.load(fixture["output"] / "patches.npz")
    assert arrays["patches"].shape == (1, 10, 36, 36, 3)
    index = [
        json.loads(line)
        for line in (fixture["output"] / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert index[0]["identity_component_id"] == "comp-a"
    assert index[0]["source_team"] == "A"


def test_patch_cache_builder_rejects_missing_component_join(tmp_path: Path) -> None:
    from build_part_guided_patch_cache import (
        CacheBuildError,
        build_patch_cache,
    )

    fixture = _patch_cache_inputs(tmp_path)
    # 两帧都给全关键点(避免被低可见度剔除),再篡改组件 bbox 使 join 全失败
    pose = tmp_path / "pose.jsonl"
    with pose.open("w") as fh:
        for frame in (0, 1):
            fh.write(json.dumps({
                "frame_idx": frame,
                "pose": {"keypoints": _keypoints()},
                "sample_id": f"game-a::sample-{frame}",
            }) + "\n")
    components = tmp_path / "components.jsonl"
    rows = [
        json.loads(line)
        for line in components.read_text().splitlines()
        if line.strip()
    ]
    for row in rows:
        row["x1"] += 5  # 超模糊容差(±2),join 必失败
    components.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # 全部样本 join 失败(2/2 > 1%)→ 系统性错位,失败关闭
    with pytest.raises(CacheBuildError, match="too many unmatched"):
        build_patch_cache(fixture["spec"], fixture["output"], 36, "train")


def test_patch_cache_builder_obs_pose_mode(tmp_path: Path) -> None:
    import cv2

    from build_part_guided_patch_cache import build_patch_cache

    frames = tmp_path / "frames"
    frames.mkdir()
    image = np.random.default_rng(11).integers(
        0, 255, size=(400, 200, 3), dtype=np.uint8
    )
    cv2.imwrite(str(frames / "f000000.jpg"), image)
    obs_pose = tmp_path / "pose.jsonl"
    with obs_pose.open("w") as fh:
        fh.write(json.dumps({
            "box": [50, 40, 150, 380],
            "frame_idx": 0,
            "identity_component_id": "comp-a",
            "pose": {"keypoints": _keypoints()},
            "sample_id": "game-a::comp-obs-000000-1",
            "source_team": "A",
        }) + "\n")
        fh.write(json.dumps({
            "box": [50, 40, 150, 380],
            "frame_idx": 0,
            "identity_component_id": "comp-b",
            "pose": {"keypoints": [None] * 17},
            "sample_id": "game-a::comp-obs-000000-2",
            "source_team": "B",
        }) + "\n")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "games": [{
            "frames_dir": str(frames),
            "game_id": "game-a",
            "obs_pose": str(obs_pose),
        }]
    }))
    manifest = build_patch_cache(spec, tmp_path / "cache-obs", 36, "train")
    # 全 None 关键点的观测被低可见度剔除留痕,有效观测正常入缓存
    assert manifest["summary"]["samples"] == 1
    assert manifest["summary"]["dropped_low_visibility"] == 1
    index = [
        json.loads(line)
        for line in (tmp_path / "cache-obs" / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert index[0]["identity_component_id"] == "comp-a"
    assert index[0]["source_team"] == "A"


def _teacher_json(path: Path) -> Path:
    _write_json(
        path,
        {
            "config": {
                "features": [
                    "d_shoe", "d_face", "d_knee_r", "d_knee_l",
                    "d_skin", "d_upperarm",
                ]
            },
            "model": {
                "coef": [1.0] * 6,
                "mu": [0.0] * 6,
                "sd": [1.0] * 6,
            },
        },
    )
    return path


def _det_vector(shoe: float) -> dict:
    return {
        "face_lab": [10.0, 0.0, 0.0],
        "knee_lab_l": [10.0, 0.0, 0.0],
        "knee_lab_r": [10.0, 0.0, 0.0],
        "shoe_lab": [shoe, 0.0, 0.0],
        "skin_lab": [10.0, 0.0, 0.0],
        "upperarm_lab": [10.0, 0.0, 0.0],
    }


def test_teacher_score_matrix_and_masking(tmp_path: Path) -> None:
    teacher = train_mod.load_distill_teacher(_teacher_json(tmp_path / "t.json"))
    assert teacher["mapping"] == [0, 1, 3, 2, 4, 5]  # d_knee_r 在 d_knee_l 前
    vectors = np.stack(
        [
            np.array([0.0, 0, 0] + [10.0, 0, 0] * 5),       # shoe=0
            np.array([5.0, 0, 0] + [10.0, 0, 0] * 5),       # shoe=5
            np.array([np.nan] * 3 + [10.0, 0, 0] * 5),      # 缺 shoe 组
        ]
    )
    scores, valid = train_mod.teacher_score_matrix(vectors, teacher)
    assert valid[0, 1] and scores[0, 1] == pytest.approx(5.0)
    # 缺一组仍有 5 组有效 → 有效
    assert valid[0, 2]
    # 缺两组(4 组有效阈值边界)→ 仍有效;缺三组 → 无效
    vectors[2, 3:6] = np.nan  # 再缺 face
    scores, valid = train_mod.teacher_score_matrix(vectors, teacher)
    assert valid[0, 2]
    vectors[2, 6:9] = np.nan  # 缺到 3 组
    scores, valid = train_mod.teacher_score_matrix(vectors, teacher)
    assert not valid[0, 2]

    bad = tmp_path / "bad.json"
    _write_json(bad, {"config": {"features": ["d_prop"]},
                      "model": {"coef": [1.0], "mu": [0.0], "sd": [1.0]}})
    with pytest.raises(train_mod.TrainError, match="unsupported teacher feature"):
        train_mod.load_distill_teacher(bad)


def test_distill_loss_alignment() -> None:
    # 8 点两类(28 个 pair,超过 8 pair 下限):教师同序 → 低 loss,反序 → 高。
    rng = np.random.default_rng(4)
    a = torch.tensor(rng.normal([1.0, 0.0], 0.01, size=(4, 2)), dtype=torch.float32)
    b = torch.tensor(rng.normal([-1.0, 0.0], 0.01, size=(4, 2)), dtype=torch.float32)
    embeddings = torch.nn.functional.normalize(torch.cat([a, b]), dim=-1)
    n = 8
    scores = torch.zeros(n, n)
    valid = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        for j in range(i + 1, n):
            same = (i < 4) == (j < 4)
            scores[i, j] = scores[j, i] = 0.1 if same else 2.0
            valid[i, j] = valid[j, i] = True
    good = train_mod.distill_loss(embeddings, scores, valid)
    bad = train_mod.distill_loss(embeddings, -scores, valid)
    assert good < bad
    assert good < 0.05
    # 有效 pair 不足 8 → 零损失(不 nan)
    few = train_mod.distill_loss(embeddings, scores, valid & False)
    assert float(few) == 0.0


def test_train_tiny_with_distillation(tmp_path: Path) -> None:
    cache = _tiny_cache(tmp_path)
    det = tmp_path / "det.jsonl"
    with det.open("w") as fh:
        for comp, shoe in (("comp-a", 10.0), ("comp-b", 90.0)):
            for frame in range(4):
                fh.write(json.dumps({
                    "sample_id": f"game-a::{comp}-{frame}",
                    **_det_vector(shoe),
                }) + "\n")
    teacher = _teacher_json(tmp_path / "teacher.json")
    args = Namespace(
        cache=cache,
        output=tmp_path / "run-distill",
        device="cpu",
        epochs=3,
        lr=3e-4,
        weight_decay=1e-4,
        seed=7,
        size=32,
        width=8,
        embed_dim=16,
        temperature=0.1,
        batch_components=2,
        hard_negative_frac=0.0,
        distill_features=[det],
        distill_teacher=teacher,
        distill_weight=0.5,
        samples_per_component=4,
    )
    manifest = train(args)
    record = json.loads((args.output / "training-record.json").read_text())
    assert record["config"]["distill_weight"] == 0.5
    assert record["config"]["distill_teacher"]["sha256"] == sha256_file(teacher)
    assert record["config"]["distill_features"][0]["sha256"] == sha256_file(det)
    assert "distill_loss" in record["curve"][1]
    for name, expected in manifest["outputs"].items():
        assert sha256_file(args.output / name) == expected


def test_distill_requires_sidecars(tmp_path: Path) -> None:
    cache = _tiny_cache(tmp_path)
    args = Namespace(
        cache=cache,
        output=tmp_path / "run-x",
        device="cpu",
        epochs=1,
        lr=3e-4,
        weight_decay=1e-4,
        seed=7,
        size=32,
        width=8,
        embed_dim=16,
        temperature=0.1,
        batch_components=2,
        hard_negative_frac=0.0,
        distill_features=None,
        distill_teacher=None,
        distill_weight=0.5,
        samples_per_component=4,
    )
    with pytest.raises(train_mod.TrainError, match="requires --distill"):
        train(args)
