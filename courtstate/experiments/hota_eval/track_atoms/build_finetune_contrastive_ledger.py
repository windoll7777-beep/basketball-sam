"""Build the contrastive fine-tune ledger from Gold benchmark packages (pure).

为 KPR backbone 篮球域对比微调准备身份台账:sample → sequence →
identity_component(同组件为正,不同组件为负,同帧同队难负组件对优先)。
只读 benchmark package 的 checksum 绑定产物(samples/sequences/private_pairs
由 package manifest 绑定,pose 由调用方提供 path+sha 绑定),不引入任何
test 场次信息——哪些 package 算 train 由调用方决定并写进 manifest。

与 adapter 一样,本脚本刻意不 import 同目录模块(它们顶层依赖 cv2),
sha256/jsonl 助手在本文件内自实现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REQUIRED_PACKAGE_OUTPUTS = ("private_pairs.jsonl", "samples.jsonl", "sequences.jsonl")
RELATION_SAME = "same_identity"
RELATION_DIFFERENT = "different_identity"


class LedgerError(Exception):
    """绑定不符、输入缺失、组件归属断裂或格式非法,失败关闭。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _load_json(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LedgerError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise LedgerError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LedgerError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise LedgerError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


def _load_bound_package(package_dir: Path) -> dict:
    """重算 benchmark package manifest outputs checksum;不信任自报值。"""

    manifest_path = package_dir / "manifest.json"
    if not package_dir.is_dir() or not manifest_path.is_file():
        raise LedgerError(f"package is incomplete: {package_dir}")
    manifest = _load_json(manifest_path, "package manifest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise LedgerError("package manifest has no output bindings")
    for name in REQUIRED_PACKAGE_OUTPUTS:
        expected = outputs.get(name)
        file = package_dir / name
        if not isinstance(expected, str) or not file.is_file():
            raise LedgerError(f"package manifest does not bind {name}")
        if sha256_file(file) != expected:
            raise LedgerError(f"package output checksum mismatch: {name}")
    return {
        "dir": package_dir,
        "manifest_sha256": sha256_file(manifest_path),
        "pairs": _load_rows(package_dir / "private_pairs.jsonl", "private_pairs"),
        "samples": _load_rows(package_dir / "samples.jsonl", "samples"),
        "sequences": _load_rows(package_dir / "sequences.jsonl", "sequences"),
    }


def build_component_index(
    pairs: list[dict], sequences: list[dict], samples: list[dict]
) -> tuple[dict[str, str], dict[str, list[str]], list[tuple[str, str]]]:
    """sequence→component、component→sample_ids、难负组件边;断裂即失败关闭。"""

    sequence_component: dict[str, str] = {}
    hard_edges: set[tuple[str, str]] = set()
    for pair in pairs:
        for side_key, component_key in (
            ("left_sequence_id", "left_component_id"),
            ("right_sequence_id", "right_component_id"),
        ):
            sequence_id = pair.get(side_key)
            component_id = pair.get(component_key)
            if not isinstance(sequence_id, str) or not isinstance(component_id, str):
                raise LedgerError(f"pair {pair.get('pair_id')} lacks {side_key}")
            existing = sequence_component.get(sequence_id)
            if existing is not None and existing != component_id:
                raise LedgerError(
                    f"sequence {sequence_id} maps to two components:"
                    f" {existing} vs {component_id}"
                )
            sequence_component[sequence_id] = component_id
        if pair.get("label") == RELATION_DIFFERENT and pair.get("hard_negative") is True:
            edge = tuple(
                sorted([pair["left_component_id"], pair["right_component_id"]])
            )
            hard_edges.add(edge)

    component_samples: dict[str, list[str]] = {}
    sample_component: dict[str, str] = {}
    sample_index = {row.get("sample_id"): row for row in samples}
    for sequence in sequences:
        sequence_id = sequence.get("sequence_id")
        component_id = sequence_component.get(sequence_id)
        if component_id is None:
            raise LedgerError(f"sequence {sequence_id} has no component binding")
        bucket = component_samples.setdefault(component_id, [])
        for sample_id in sequence.get("sample_ids") or []:
            if sample_id not in sample_index:
                raise LedgerError(f"sequence references unknown sample: {sample_id}")
            owner = sample_component.get(sample_id)
            if owner is not None and owner != component_id:
                raise LedgerError(
                    f"sample {sample_id} belongs to two components:"
                    f" {owner} vs {component_id}"
                )
            sample_component[sample_id] = component_id
            # 同一样本可出现在同组件的多个窗口序列里,去重不视为冲突。
            if owner is None:
                bucket.append(sample_id)
    return (
        sequence_component,
        {key: sorted(value) for key, value in sorted(component_samples.items())},
        sorted(hard_edges),
    )


def swin_freeze_rule(parameter_name: str, total_stages: int) -> bool:
    """True = 冻结。冻结 Swin 前 total_stages-1 个 stage,只训最后一级+头。"""

    prefix = "backbone_appearance_feature_extractor.model.layers."
    if parameter_name.startswith(prefix):
        stage = parameter_name[len(prefix) :].split(".", 1)[0]
        if stage.isdigit() and int(stage) < total_stages - 1:
            return True
    if parameter_name.startswith(
        "backbone_appearance_feature_extractor.patch_embed."
    ) or parameter_name.startswith(
        "backbone_appearance_feature_extractor.masks_patch_embed."
    ):
        return True
    return False


def build_ledger(
    package_dirs: list[Path], pose_paths: list[Path], output: Path
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if len(package_dirs) != len(pose_paths):
        raise LedgerError("packages and poses must pair up")
    rows = []
    games = {}
    for package_dir, pose_path in zip(package_dirs, pose_paths, strict=True):
        package = _load_bound_package(package_dir)
        if not pose_path.is_file():
            raise LedgerError(f"pose file is missing: {pose_path}")
        pose_sha256 = sha256_file(pose_path)
        _, component_samples, hard_edges = build_component_index(
            package["pairs"], package["sequences"], package["samples"]
        )
        sample_lookup = {row["sample_id"]: row for row in package["samples"]}
        game_ids = {row.get("game_id") for row in package["samples"]}
        if len(game_ids) != 1:
            raise LedgerError(f"package mixes games: {sorted(game_ids)}")
        game_id = game_ids.pop()
        if game_id in games:
            raise LedgerError(f"duplicate package for game: {game_id}")
        sample_count = 0
        for component_id, sample_ids in component_samples.items():
            for sample_id in sample_ids:
                sample = sample_lookup[sample_id]
                rows.append(
                    {
                        "component_id": component_id,
                        "frame_idx": sample.get("frame_idx"),
                        "game_id": game_id,
                        "sample_id": sample_id,
                    }
                )
                sample_count += 1
        games[game_id] = {
            "components": len(component_samples),
            "hard_negative_edges": len(hard_edges),
            "package_manifest": {
                "path": str(package_dir / "manifest.json"),
                "sha256": package["manifest_sha256"],
            },
            "pose": {"path": str(pose_path), "sha256": pose_sha256},
            "samples": sample_count,
        }
    rows.sort(key=lambda row: (row["game_id"], row["component_id"], row["frame_idx"], row["sample_id"]))
    output.mkdir(parents=True)
    ledger_path = output / "contrastive-ledger.jsonl"
    write_jsonl(ledger_path, rows)
    manifest = {
        "competition": "CBA",
        "games": games,
        "gold_eligible": False,
        "ledger_mode": "kpr_basketball_contrastive_finetune",
        "outputs": {"contrastive-ledger.jsonl": sha256_file(ledger_path)},
        "schema_version": 1,
        "summary": {
            "components": sum(game["components"] for game in games.values()),
            "games": len(games),
            "hard_negative_edges": sum(
                game["hard_negative_edges"] for game in games.values()
            ),
            "samples": len(rows),
        },
        "training_allowed": True,
    }
    write_json(output / "ledger-manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path, action="append", dest="packages")
    parser.add_argument("--pose", required=True, type=Path, action="append", dest="poses")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_ledger(args.packages, args.poses, args.output)
    except (
        LedgerError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
