"""Build a read-only temporal identity dataset adapter view of a gated package.

只读 adapter:不训练、不生成伪标签、不修改 package。加载 package 前强制执行
训练就绪 Gate:必须提供 audit_temporal_identity_training_readiness.py 输出的
readiness report,并核对 report 与其 audit manifest 的 checksum 链确实绑定该
package 的 manifest sha256,防止拿别的 package 的 ready 报告冒充。ready=false
时 training 模式失败关闭;audit 模式只产出 advisory 视图,固定
training_allowed=false。目标窗口每侧 8-16 帧:不足 8 帧一律不 padded 复制帧,
只用 attention mask 并计数 below_target_window;超过 16 帧按 seed 合同保留靠近
anchor 的一侧并计数 truncated_to_target_window。

与 readiness audit 一样,本脚本刻意不 import 同目录模块(它们顶层依赖 cv2),
sha256/jsonl 助手在本文件内自实现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

READINESS_AUDIT_MODE = "cba_temporal_identity_training_readiness"
TARGET_WINDOW_MIN = 8
TARGET_WINDOW_MAX = 16
REQUIRED_PACKAGE_OUTPUTS = ("private_pairs.jsonl", "samples.jsonl", "sequences.jsonl")
MODES = ("audit", "training")
FORBIDDEN_PUBLIC_KEYS = {
    "generic_kpr_distance",
    "gold_eligible",
    "hard_negative",
    "hard_negative_reason",
    "identity_component_id",
    "label",
    "left_sequence_id",
    "pair_id",
    "provisional_single_review",
    "review_id",
    "review_tier",
    "right_sequence_id",
    "source_case_id",
}


class AdapterError(Exception):
    """Gate 绑定不符、输入缺失、checksum 不符或格式非法,失败关闭。"""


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
        raise AdapterError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise AdapterError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AdapterError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"{description} has an invalid JSON line") from exc
        if not isinstance(row, dict):
            raise AdapterError(f"{description} rows must be JSON objects")
        rows.append(row)
    return rows


def _sample_key(row: dict) -> str | None:
    key = row.get("dataset_sample_id") or row.get("sample_id")
    return key if isinstance(key, str) and key else None


def _load_package(package_dir: Path) -> dict:
    """读 package 并重算 manifest outputs checksum;不信任自报值。"""

    manifest_path = package_dir / "manifest.json"
    if not package_dir.is_dir() or not manifest_path.is_file():
        raise AdapterError(f"package is incomplete: {package_dir}")
    manifest = _load_json(manifest_path, "package manifest")
    if manifest.get("competition") != "CBA":
        raise AdapterError("package manifest lacks explicit competition=CBA")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise AdapterError("package manifest has no output bindings")
    for name in REQUIRED_PACKAGE_OUTPUTS:
        if name not in outputs:
            raise AdapterError(f"package manifest does not bind {name}")
    for name, expected in sorted(outputs.items()):
        if not isinstance(expected, str) or not expected:
            raise AdapterError(f"package output binding has no sha256: {name}")
        file = package_dir / name
        if not file.is_file() or sha256_file(file) != expected:
            raise AdapterError(f"package output checksum mismatch: {name}")
    return {
        "dir": package_dir,
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "pairs": _load_rows(package_dir / "private_pairs.jsonl", "private_pairs"),
        "samples": _load_rows(package_dir / "samples.jsonl", "samples"),
        "sequences": _load_rows(package_dir / "sequences.jsonl", "sequences"),
    }


def _load_readiness(report_path: Path) -> tuple[dict, dict]:
    """读 readiness report 并封闭它与其 audit manifest 的 checksum 链。"""

    if not report_path.is_file():
        raise AdapterError(f"readiness report is missing: {report_path}")
    audit_manifest_path = report_path.parent / "manifest.json"
    if not audit_manifest_path.is_file():
        raise AdapterError(
            f"readiness audit manifest is missing: {audit_manifest_path}"
        )
    audit_manifest = _load_json(audit_manifest_path, "readiness audit manifest")
    outputs = audit_manifest.get("outputs")
    if (
        not isinstance(outputs, dict)
        or outputs.get("readiness_report.json") != sha256_file(report_path)
    ):
        raise AdapterError(
            "readiness report checksum does not match its audit manifest"
        )
    report = _load_json(report_path, "readiness report")
    if (
        report.get("audit_mode") != READINESS_AUDIT_MODE
        or report.get("advisory_only") is not True
    ):
        raise AdapterError("input is not a training-readiness report")
    return report, audit_manifest


def _require_package_binding(
    report: dict, audit_manifest: dict, package_manifest_sha256: str
) -> None:
    """核对 readiness 链确实绑定本 package,防止冒充 ready 报告。"""

    entries = report.get("packages")
    if not isinstance(entries, list):
        raise AdapterError("readiness report binds no packages")
    matches = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("manifest_sha256") == package_manifest_sha256
    ]
    if len(matches) != 1:
        raise AdapterError(
            "readiness report does not bind this package manifest checksum"
        )
    inputs = audit_manifest.get("inputs")
    bound = inputs.get("packages") if isinstance(inputs, dict) else None
    if not isinstance(bound, list) or not any(
        isinstance(entry, dict)
        and entry.get("manifest_sha256") == package_manifest_sha256
        for entry in bound
    ):
        raise AdapterError(
            "readiness audit manifest does not bind this package manifest checksum"
        )


def _pair_review_tier(pair: dict) -> str | None:
    tier = pair.get("review_tier")
    if isinstance(tier, str) and tier:
        return tier
    if pair.get("provisional_single_review") is True:
        return "provisional_single_review"
    return None


def _window(
    observations: list[dict], side: str
) -> tuple[list[dict], list[int], bool, bool]:
    """按目标窗口 8-16 截断/掩码;不足 8 帧不复制,超长保留靠近 anchor 侧。"""

    truncated = len(observations) > TARGET_WINDOW_MAX
    if truncated:
        observations = (
            observations[-TARGET_WINDOW_MAX:]
            if side == "left"
            else observations[:TARGET_WINDOW_MAX]
        )
    below = len(observations) < TARGET_WINDOW_MIN
    mask = [1] * len(observations) + [0] * (TARGET_WINDOW_MAX - len(observations))
    return observations, mask, below, truncated


def _sequence_view(
    sequence: dict, side: str, sample_lookup: dict[str, dict]
) -> tuple[dict, bool, bool]:
    sequence_id = sequence.get("sequence_id")
    sample_ids = sequence.get("sample_ids")
    if not isinstance(sequence_id, str) or not isinstance(sample_ids, list):
        raise AdapterError("package sequence row has invalid id/sample_ids")
    keyed = []
    for sample_id in sample_ids:
        row = sample_lookup.get(sample_id)
        if row is None:
            raise AdapterError(f"sequence references unknown sample: {sample_id}")
        frame_idx = row.get("frame_idx")
        bbox = row.get("bbox")
        if not isinstance(frame_idx, int) or not isinstance(bbox, list):
            raise AdapterError(f"sample has invalid frame_idx/bbox: {sample_id}")
        keyed.append(
            (
                frame_idx,
                sample_id,
                {
                    "bbox": bbox,
                    "detection_score": row.get("detection_score"),
                    "frame_idx": frame_idx,
                    "frame_sha256": row.get("frame_sha256"),
                },
            )
        )
    keyed.sort(key=lambda item: (item[0], item[1]))
    observations, mask, below, truncated = _window(
        [item[2] for item in keyed], side
    )
    view = {
        "attention_mask": mask,
        "below_target_window": below,
        "frame_count": len(observations),
        "game_id": sequence.get("game_id"),
        "observations": observations,
        "sequence_id": sequence_id,
        "split": sequence.get("split"),
        "truncated_to_target_window": truncated,
    }
    return view, below, truncated


def _scan_public_leak(rows: list[dict]) -> None:
    for row in rows:
        leaked = FORBIDDEN_PUBLIC_KEYS.intersection(row)
        for observation in row.get("observations", []):
            leaked |= FORBIDDEN_PUBLIC_KEYS.intersection(observation)
        if leaked:
            raise AdapterError(
                f"public sequence leaks private fields: {sorted(leaked)}"
            )


def build_dataset(
    package_dir: Path, report_path: Path, mode: str, output: Path
) -> dict:
    if mode not in MODES:
        raise AdapterError(f"mode must be one of {MODES}")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    package = _load_package(package_dir)
    report, audit_manifest = _load_readiness(report_path)
    _require_package_binding(report, audit_manifest, package["manifest_sha256"])
    ready = report.get("ready") is True
    if mode == "training" and not ready:
        raise AdapterError(
            "readiness report is not_ready; training mode refuses to load this package"
        )

    sample_lookup = {}
    for row in package["samples"]:
        key = _sample_key(row)
        if key is None or key in sample_lookup:
            raise AdapterError("package sample IDs must be unique and non-null")
        sample_lookup[key] = row

    # 每条 sequence 的左右侧由 pair 归属决定;同一 sequence 不得两侧混用。
    sequence_side: dict[str, str] = {}
    pairs = sorted(
        (pair for pair in package["pairs"] if isinstance(pair.get("pair_id"), str)),
        key=lambda pair: pair["pair_id"],
    )
    for pair in pairs:
        for side, key in (("left", "left_sequence_id"), ("right", "right_sequence_id")):
            sequence_id = pair.get(key)
            if not isinstance(sequence_id, str):
                raise AdapterError(f"pair {pair['pair_id']} lacks {key}")
            existing = sequence_side.get(sequence_id)
            if existing is not None and existing != side:
                raise AdapterError(
                    f"sequence {sequence_id} is used as both left and right side"
                )
            sequence_side[sequence_id] = side

    public_rows = []
    below_target = 0
    truncated = 0
    sequences = sorted(
        package["sequences"],
        key=lambda row: (
            str(row.get("game_id")),
            str(row.get("split")),
            str(row.get("sequence_id")),
        ),
    )
    for sequence in sequences:
        sequence_id = sequence.get("sequence_id")
        side = sequence_side.get(sequence_id)
        if side is None:
            raise AdapterError(f"sequence {sequence_id} is not referenced by any pair")
        view, below, was_truncated = _sequence_view(sequence, side, sample_lookup)
        below_target += int(below)
        truncated += int(was_truncated)
        public_rows.append(view)
    _scan_public_leak(public_rows)

    private_rows = []
    for pair in pairs:
        private_rows.append(
            {
                "game_id": pair.get("game_id"),
                "generic_kpr_distance": pair.get("generic_kpr_distance"),
                "hard_negative": pair.get("hard_negative"),
                "hard_negative_reason": pair.get("hard_negative_reason"),
                "label": pair.get("label"),
                "left_sequence_id": pair.get("left_sequence_id"),
                "pair_id": pair["pair_id"],
                "review_tier": _pair_review_tier(pair),
                "right_sequence_id": pair.get("right_sequence_id"),
                "source_case_id": pair.get("source_case_id"),
                "split": pair.get("split"),
                "training_allowed": mode == "training",
            }
        )

    output.mkdir(parents=True)
    sequences_path = output / "dataset_sequences.jsonl"
    labels_path = output / "private_labels.jsonl"
    write_jsonl(sequences_path, public_rows)
    write_jsonl(labels_path, private_rows)
    gates_failed = sorted(
        name
        for name, gate in (report.get("gates") or {}).items()
        if isinstance(gate, dict) and gate.get("passed") is not True
    )
    manifest = {
        "adapter_mode": "temporal_identity_dataset_adapter",
        "advisory_only": True,
        "competition": "CBA",
        "gold_eligible": False,
        "inputs": {
            "package": {
                "manifest_sha256": package["manifest_sha256"],
                "path": str(package_dir),
            },
            "readiness_audit_manifest": {
                "path": str(report_path.parent / "manifest.json"),
                "sha256": sha256_file(report_path.parent / "manifest.json"),
            },
            "readiness_report": {
                "path": str(report_path),
                "sha256": sha256_file(report_path),
            },
        },
        "mode": mode,
        "outputs": {
            "dataset_sequences.jsonl": sha256_file(sequences_path),
            "private_labels.jsonl": sha256_file(labels_path),
        },
        "production_change_allowed": False,
        "pseudo_labels": False,
        "readiness": {"gates_failed": gates_failed, "ready": ready},
        "schema_version": 1,
        "summary": {
            "below_target_window": below_target,
            "games": len({row["game_id"] for row in public_rows}),
            "pairs": len(private_rows),
            "sequences": len(public_rows),
            "splits": dict(
                sorted(
                    {
                        split: sum(
                            1 for row in public_rows if row["split"] == split
                        )
                        for split in {row["split"] for row in public_rows}
                    }.items()
                )
            ),
            "target_window": {"max": TARGET_WINDOW_MAX, "min": TARGET_WINDOW_MIN},
            "truncated_to_target_window": truncated,
        },
        "training_allowed": mode == "training",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--readiness-report", required=True, type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_dataset(
            args.package, args.readiness_report, args.mode, args.output
        )
    except (
        AdapterError,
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
