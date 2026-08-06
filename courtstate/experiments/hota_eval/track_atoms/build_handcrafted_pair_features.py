"""Build handcrafted deterministic pair features for temporal identity training.

把手工确定性特征系统(extract_deterministic_identity_features.py 的逐帧
patch 特征)按 fit_deterministic_identity_lr.py 的既定逻辑(剔脏帧 →
median 池化 → pair 级 Lab/比例距离)聚合成每个 pair 的手工距离向量,
供 train_temporal_identity_head.py --pair-features 融合进 pair MLP。

数据纪律:只处理 adapter labels 里 split ∈ {train, tune} 的 pair;test split
已封存,本脚本不读取、不输出任何 test pair。全链 checksum 绑定(package
manifest → adapter manifest → det-feats 文件),任何一环不符即失败关闭。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from fit_deterministic_identity_lr import (
    pair_distances,
    pool_side,
    trim_outlier_frames,
)

HANDCRAFTED_FEATURES = [
    "d_shoe",
    "d_face",
    "d_knee_l",
    "d_knee_r",
    "d_skin",
    "d_upperarm",
    "d_prop",
]
ALLOWED_SPLITS = ("train", "tune")


class BuildError(Exception):
    """绑定不符、覆盖缺失或格式非法,失败关闭。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise BuildError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BuildError(f"{description} has an invalid JSON line") from exc
        if not isinstance(row, dict):
            raise BuildError(f"{description} rows must be JSON objects")
        rows.append(row)
    return rows


def _load_bound_package(package_dir: Path) -> dict:
    """重算 seed package manifest outputs checksum;不信任自报值。"""

    manifest_path = package_dir / "manifest.json"
    if not package_dir.is_dir() or not manifest_path.is_file():
        raise BuildError(f"package is incomplete: {package_dir}")
    manifest = _load_json(manifest_path, "package manifest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise BuildError("package manifest has no output bindings")
    bound = {"manifest_sha256": sha256_file(manifest_path)}
    for name in ("samples.jsonl", "sequences.jsonl"):
        expected = outputs.get(name)
        file = package_dir / name
        if not isinstance(expected, str) or not file.is_file():
            raise BuildError(f"package manifest does not bind {name}")
        if sha256_file(file) != expected:
            raise BuildError(f"package output checksum mismatch: {name}")
        bound[name] = _load_rows(file, f"package {name}")
    return bound


def _load_bound_dataset(dataset_dir: Path, package_manifest_sha256: str) -> list[dict]:
    """核对 adapter 为 training 模式且绑定本 package;返回 labels。"""

    manifest_path = dataset_dir / "manifest.json"
    labels_path = dataset_dir / "private_labels.jsonl"
    for path in (manifest_path, labels_path):
        if not path.is_file():
            raise BuildError(f"adapter output is missing: {path}")
    manifest = _load_json(manifest_path, "adapter manifest")
    if manifest.get("mode") != "training" or manifest.get("training_allowed") is not True:
        raise BuildError("adapter output is not a training-mode dataset view")
    bound = (manifest.get("inputs") or {}).get("package") or {}
    if bound.get("manifest_sha256") != package_manifest_sha256:
        raise BuildError("adapter manifest does not bind this package")
    outputs = manifest.get("outputs") or {}
    if outputs.get("private_labels.jsonl") != sha256_file(labels_path):
        raise BuildError("adapter private_labels checksum mismatch")
    return _load_rows(labels_path, "adapter private labels"), sha256_file(manifest_path)


def _load_det_feats(paths: list[Path]) -> dict[str, dict]:
    """逐文件校验单游戏、sample_id 唯一;返回 source_sample_id → 特征行。"""

    indexed: dict[str, dict] = {}
    for path in paths:
        if not path.is_file():
            raise BuildError(f"det-feats file is missing: {path}")
        games = set()
        for row in _load_rows(path, f"det-feats {path}"):
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or "::" not in sample_id:
                raise BuildError(f"det-feats row has invalid sample_id: {path}")
            if sample_id in indexed:
                raise BuildError(f"duplicate det-feats sample: {sample_id}")
            games.add(sample_id.split("::", 1)[0])
            indexed[sample_id] = row
        if len(games) != 1:
            raise BuildError(f"det-feats file mixes games: {sorted(games)}")
    return indexed


def build_pair_features(
    package_dir: Path,
    dataset_dir: Path,
    det_feats_paths: list[Path],
    output: Path,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    package = _load_bound_package(package_dir)
    labels, adapter_sha256 = _load_bound_dataset(
        dataset_dir, package["manifest_sha256"]
    )
    feats = _load_det_feats(det_feats_paths)

    sample_to_source = {}
    for row in package["samples.jsonl"]:
        dataset_id = row.get("dataset_sample_id")
        source_id = row.get("source_sample_id")
        if not isinstance(dataset_id, str) or not isinstance(source_id, str):
            raise BuildError("package sample has invalid id mapping")
        sample_to_source[dataset_id] = source_id
    sequences = {}
    for row in package["sequences.jsonl"]:
        sequence_id = row.get("sequence_id")
        sample_ids = row.get("sample_ids")
        if not isinstance(sequence_id, str) or not isinstance(sample_ids, list):
            raise BuildError("package sequence row is malformed")
        sequences[sequence_id] = sample_ids

    pairs = sorted(
        (row for row in labels if row.get("split") in ALLOWED_SPLITS),
        key=lambda row: row["pair_id"],
    )
    if not pairs:
        raise BuildError("adapter labels lack train/tune pairs")

    out_pairs: dict[str, dict] = {}
    coverage = {name: 0 for name in HANDCRAFTED_FEATURES}
    for pair in pairs:
        pair_id = pair["pair_id"]
        side_rows = {}
        for side, key in (("left", "left_sequence_id"), ("right", "right_sequence_id")):
            sequence_id = pair.get(key)
            if sequence_id not in sequences:
                raise BuildError(f"pair {pair_id} references unknown sequence")
            rows = []
            for dataset_id in sequences[sequence_id]:
                source_id = sample_to_source.get(dataset_id)
                if source_id is None:
                    raise BuildError(f"sequence sample not in package: {dataset_id}")
                row = feats.get(source_id)
                if row is not None:  # 与 LR 管线一致:缺帧特征跳过,池化剩余帧
                    rows.append(row)
            side_rows[side] = rows
        left_rows, _ = trim_outlier_frames(side_rows["left"])
        right_rows, _ = trim_outlier_frames(side_rows["right"])
        dist = pair_distances(
            pool_side(left_rows), pool_side(right_rows), d_appr=0.0
        )
        values = {}
        for name in HANDCRAFTED_FEATURES:
            value = dist.get(name)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                values[name] = None
            else:
                values[name] = round(float(value), 6)
                coverage[name] += 1
        out_pairs[pair_id] = values

    payload = {
        "competition": "CBA",
        "features": HANDCRAFTED_FEATURES,
        "feature_mode": "handcrafted_pair_distances",
        "inputs": {
            "adapter_manifest": {
                "path": str(dataset_dir / "manifest.json"),
                "sha256": adapter_sha256,
            },
            "det_feats": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in sorted(det_feats_paths)
            ],
            "package_manifest": {
                "path": str(package_dir / "manifest.json"),
                "sha256": package["manifest_sha256"],
            },
        },
        "pairs": out_pairs,
        "pipeline": {
            "note": "trim_outlier_frames(z=2.5,max_drop=2) → pool_side(median)"
            " → pair_distances(Lab 欧氏/比例向量);与 fit_deterministic_identity_lr"
            " trim=True 口径一致;d_appr 不含在内(= 头的 base 路径)",
            "trim": True,
        },
        "schema_version": 1,
        "splits": sorted({row["split"] for row in pairs}),
        "summary": {
            "non_null_per_feature": coverage,
            "pairs": len(out_pairs),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--det-feats", required=True, type=Path, action="append", dest="det_feats"
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = build_pair_features(
            args.package, args.dataset, args.det_feats, args.output
        )
    except (BuildError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
