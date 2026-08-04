"""Fail-closed acceptance evaluation of the temporal identity model on test.

输入 = 冻结权重对 test split 的逐对 distance jsonl(+其 infer manifest)+
tune 冻结阈值;绑定 seed-v3 package 与 adapter training 视图,逐对重算判定
与 AUC,输出三条硬指标 pass/fail + 明细 + tune 同口径报告。

硬指标(v3 验收合同 2026-08-02 冻结,全部满足才算过):
  错并(different 判 same)= 0;错拆(same 判 different)≤ 1;
  pair AUC ≥ 0.90 且 > generic KPR 同集基线(由绑定的 generic_kpr_distance
  逐对重算,不接受自报值)。
任何输入缺失、pair 缺/多、checksum 或绑定不符 → 拒绝判分(exit 2),
不降级、不补缺。判分完成但门槛未过 → exit 0 且 overall_pass=false。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from temporal_identity_metrics import (
    LABEL_SAME,
    metric_report,
    rank_auc,
)

AUC_FLOOR = 0.90
SPLIT_ERROR_ALLOWANCE = 1
MERGE_ERROR_ALLOWANCE = 0


class EvalError(Exception):
    """输入缺失、绑定不符、checksum 不符或格式非法,失败关闭拒绝判分。"""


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


def _load_json(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvalError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise EvalError(f"{description} rows must be JSON objects")
            rows.append(row)
    return rows


def _require_bound_file(meta: object, description: str) -> Path:
    if not isinstance(meta, dict):
        raise EvalError(f"missing bound {description}")
    path = Path(str(meta.get("path", "")))
    if not path.is_file() or sha256_file(path) != meta.get("sha256"):
        raise EvalError(f"bound {description} checksum mismatch")
    return path


def _load_bound_dataset(dataset_dir: Path, package_dir: Path) -> dict:
    """核对 adapter training 视图与其对 seed package 的绑定(test source 校验)。"""

    manifest_path = dataset_dir / "manifest.json"
    labels_path = dataset_dir / "private_labels.jsonl"
    sequences_path = dataset_dir / "dataset_sequences.jsonl"
    package_manifest_path = package_dir / "manifest.json"
    for path in (manifest_path, labels_path, sequences_path, package_manifest_path):
        if not path.is_file():
            raise EvalError(f"required input is missing: {path}")
    manifest = _load_json(manifest_path, "adapter manifest")
    if manifest.get("mode") != "training" or manifest.get("training_allowed") is not True:
        raise EvalError("adapter output is not a training-mode dataset view")
    outputs = manifest.get("outputs") or {}
    if outputs.get("private_labels.jsonl") != sha256_file(labels_path):
        raise EvalError("adapter private_labels checksum mismatch")
    if outputs.get("dataset_sequences.jsonl") != sha256_file(sequences_path):
        raise EvalError("adapter dataset_sequences checksum mismatch")
    package_manifest_sha256 = sha256_file(package_manifest_path)
    bound = (manifest.get("inputs") or {}).get("package") or {}
    if bound.get("manifest_sha256") != package_manifest_sha256:
        raise EvalError("adapter manifest does not bind the seed package manifest")
    package_manifest = _load_json(package_manifest_path, "seed package manifest")
    package_outputs = package_manifest.get("outputs") or {}
    pairs_path = package_dir / "private_pairs.jsonl"
    if package_outputs.get("private_pairs.jsonl") != sha256_file(pairs_path):
        raise EvalError("seed package private_pairs checksum mismatch")
    return {
        "labels": _load_rows(labels_path, "adapter private labels"),
        "manifest_sha256": sha256_file(manifest_path),
        "package_manifest_sha256": package_manifest_sha256,
        "sequences": _load_rows(sequences_path, "adapter sequences"),
    }


def _load_distances(
    distances_path: Path, distances_manifest_path: Path, training_manifest_path: Path
) -> tuple[list[dict], dict]:
    """核对 distances 确由训练产物 manifest 绑定的冻结权重产出。"""

    distances_manifest = _load_json(distances_manifest_path, "distances manifest")
    if distances_manifest.get("infer_mode") != "temporal_identity_head_inference":
        raise EvalError("input is not a temporal identity inference manifest")
    outputs = distances_manifest.get("outputs") or {}
    if outputs.get("distances.jsonl") != sha256_file(distances_path):
        raise EvalError("test distances checksum mismatch with infer manifest")
    inputs = distances_manifest.get("inputs") or {}
    if (inputs.get("training_manifest") or {}).get("sha256") != sha256_file(
        training_manifest_path
    ):
        raise EvalError("infer manifest does not bind this training manifest")
    training_manifest = _load_json(training_manifest_path, "training manifest")
    weights_meta = inputs.get("weights") or {}
    if weights_meta.get("sha256") != (training_manifest.get("outputs") or {}).get(
        "head-weights.pt"
    ):
        raise EvalError("distances were not produced by the frozen head weights")
    rows = _load_rows(distances_path, "test distances")
    return rows, training_manifest


def evaluate(args: argparse.Namespace) -> dict:
    output: Path = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    dataset = _load_bound_dataset(args.dataset, args.package)
    rows, training_manifest = _load_distances(
        args.distances, args.distances_manifest, args.training_manifest
    )

    training_dir = args.training_manifest.parent
    threshold_path = training_dir / "threshold.json"
    expected_outputs = training_manifest.get("outputs") or {}
    if expected_outputs.get("threshold.json") != sha256_file(threshold_path):
        raise EvalError("frozen threshold checksum mismatch with training manifest")
    threshold_payload = _load_json(threshold_path, "frozen threshold")
    threshold = threshold_payload.get("distance_threshold")
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise EvalError("frozen threshold payload has no distance_threshold")

    labels = {
        row["pair_id"]: row
        for row in dataset["labels"]
        if isinstance(row.get("pair_id"), str)
    }
    expected_ids = sorted(
        pair_id for pair_id, row in labels.items() if row.get("split") == "test"
    )
    seen: dict[str, float] = {}
    for row in rows:
        pair_id = row.get("pair_id")
        distance = row.get("distance")
        if not isinstance(pair_id, str) or pair_id in seen:
            raise EvalError("test distances have missing pair_id or duplicates")
        if not isinstance(distance, (int, float)) or isinstance(distance, bool):
            raise EvalError(f"test distance is not numeric: {pair_id}")
        if not 0.0 <= float(distance) <= 2.0:
            raise EvalError(f"test distance outside cosine range: {pair_id}")
        seen[pair_id] = float(distance)
    missing = sorted(set(expected_ids) - set(seen))
    extra = sorted(set(seen) - set(expected_ids))
    if missing or extra:
        raise EvalError(
            f"test distances do not match the frozen test pair set;"
            f" missing={missing} extra={extra}"
        )

    scored = []
    for pair_id in expected_ids:
        label_row = labels[pair_id]
        scored.append(
            {
                "distance": seen[pair_id],
                "label": label_row["label"],
                "pair_id": pair_id,
                "source_case_id": label_row.get("source_case_id"),
            }
        )
    number_flags_by_pair = {
        row["pair_id"]: row["number_flags"]
        for row in rows
        if isinstance(row.get("number_flags"), list) and len(row["number_flags"]) == 3
    }
    report = metric_report(scored, float(threshold))
    baseline_pairs = []
    for row in scored:
        generic = labels[row["pair_id"]].get("generic_kpr_distance")
        if not isinstance(generic, (int, float)):
            raise EvalError(f"test pair lacks generic_kpr_distance: {row['pair_id']}")
        baseline_pairs.append({"distance": float(generic), "label": row["label"]})
    baseline_auc = round(rank_auc(baseline_pairs), 6)

    # 帧区间明细:adapter 公开序列(无 label)提供 frame_idx 范围。
    frame_ranges = {}
    for sequence in dataset["sequences"]:
        frames = [obs["frame_idx"] for obs in sequence.get("observations", [])]
        if frames:
            frame_ranges[sequence["sequence_id"]] = [min(frames), max(frames)]
    pair_details = []
    for row in report["pairs"]:
        label_row = labels[row["pair_id"]]
        pair_details.append(
            {
                **row,
                "left_frames": frame_ranges.get(label_row.get("left_sequence_id")),
                "right_frames": frame_ranges.get(label_row.get("right_sequence_id")),
                "source_case_id": label_row.get("source_case_id"),
            }
        )

    confusion = report["confusion"]
    gates = {
        "auc": {
            "actual": report["auc"],
            "baseline_auc": baseline_auc,
            "floor": AUC_FLOOR,
            "passed": report["auc"] >= AUC_FLOOR and report["auc"] > baseline_auc,
        },
        "merge_errors": {
            "actual": confusion["merge_errors"],
            "allowed": MERGE_ERROR_ALLOWANCE,
            "different_total": confusion["different_total"],
            "passed": confusion["merge_errors"] <= MERGE_ERROR_ALLOWANCE,
        },
        "split_errors": {
            "actual": confusion["split_errors"],
            "allowed": SPLIT_ERROR_ALLOWANCE,
            "passed": confusion["split_errors"] <= SPLIT_ERROR_ALLOWANCE,
            "same_total": confusion["same_total"],
        },
    }
    overall_pass = all(gate["passed"] for gate in gates.values())

    # tune 同口径:由训练 manifest 绑定的 tune-distances 逐对重算。
    tune_distances_path = training_dir / "tune-distances.jsonl"
    if expected_outputs.get("tune-distances.jsonl") != sha256_file(
        tune_distances_path
    ):
        raise EvalError("tune distances checksum mismatch with training manifest")
    tune_rows = _load_rows(tune_distances_path, "tune distances")
    tune_scored = []
    for row in tune_rows:
        label_row = labels.get(row.get("pair_id"))
        if label_row is None or label_row.get("split") != "tune":
            raise EvalError(f"tune distances reference unknown pair: {row.get('pair_id')}")
        tune_scored.append(
            {
                "distance": row["distance"],
                "label": label_row["label"],
                "pair_id": row["pair_id"],
            }
        )
    tune_report = metric_report(tune_scored, float(threshold))

    # 号码通道生效范围统计(仅统计,不改判定):三档 × 标签/正误。
    number_channel = None
    if number_flags_by_pair:
        tiers = {"present_same": 0, "present_different": 0, "absent": 0}
        tier_correct = {"present_same": 0, "present_different": 0}
        tier_label_match = {"present_same": 0, "present_different": 0}
        verdicts = {row["pair_id"]: row for row in report["pairs"]}
        for pair in scored:
            flags = number_flags_by_pair.get(pair["pair_id"])
            if not flags or not flags[0]:
                tiers["absent"] += 1
                continue
            tier = "present_same" if flags[1] else "present_different"
            tiers[tier] += 1
            expected_label = LABEL_SAME if flags[1] else "different_identity"
            if pair["label"] == expected_label:
                tier_label_match[tier] += 1
            if verdicts[pair["pair_id"]]["correct"]:
                tier_correct[tier] += 1
        number_channel = {
            "label_match": tier_label_match,
            "model_correct": tier_correct,
            "note": "号码三档只做特征与统计,判定仍以模型距离+冻结阈值为准",
            "tiers": tiers,
        }

    evaluation = {
        "contract": "v3 时序身份模型验收合同(2026-08-02 冻结)",
        "data_discipline": "test 仅此一次评估;阈值/权重/选择全部来自 train+tune",
        "evaluation_mode": "temporal_identity_acceptance_eval",
        "gates": gates,
        "generic_kpr_baseline_auc": baseline_auc,
        "overall_pass": overall_pass,
        "pairs": pair_details,
        "schema_version": 1,
        "test_report": {
            "auc": report["auc"],
            "confusion": confusion,
            "distance_distribution": report["distance_distribution"],
            "threshold": threshold,
        },
        "threshold": {
            "distance_threshold": threshold,
            "frozen_on": threshold_payload.get("frozen_on"),
            "rule": threshold_payload.get("rule"),
        },
        "tune_report": {
            "auc": tune_report["auc"],
            "confusion": tune_report["confusion"],
            "distance_distribution": tune_report["distance_distribution"],
            "threshold": threshold,
        },
    }
    if number_channel is not None:
        evaluation["number_channel"] = number_channel
    if args.development_preview:
        # development preview:已作废测试集的开发预测试,数字不得当验收证据。
        evaluation.pop("overall_pass")
        evaluation.pop("contract")
        evaluation["acceptance_verdict"] = "not_an_acceptance_run"
        evaluation["development_preview"] = True
        evaluation["evaluation_mode"] = "temporal_identity_development_preview"
    output.mkdir(parents=True)
    write_json(output / "test-evaluation.json", evaluation)
    manifest = {
        "competition": "CBA",
        "evaluation_mode": "temporal_identity_acceptance_eval",
        "gold_eligible": False,
        "inputs": {
            "adapter_manifest": {
                "path": str(args.dataset / "manifest.json"),
                "sha256": dataset["manifest_sha256"],
            },
            "distances": {
                "path": str(args.distances),
                "sha256": sha256_file(args.distances),
            },
            "distances_manifest": {
                "path": str(args.distances_manifest),
                "sha256": sha256_file(args.distances_manifest),
            },
            "package_manifest": {
                "path": str(args.package / "manifest.json"),
                "sha256": dataset["package_manifest_sha256"],
            },
            "threshold": {
                "path": str(threshold_path),
                "sha256": sha256_file(threshold_path),
            },
            "training_manifest": {
                "path": str(args.training_manifest),
                "sha256": sha256_file(args.training_manifest),
            },
        },
        "outputs": {"test-evaluation.json": sha256_file(output / "test-evaluation.json")},
        "production_change_allowed": False,
        "schema_version": 1,
        "summary": {
            "development_preview": bool(args.development_preview),
            "overall_pass": None if args.development_preview else overall_pass,
            "pairs": len(scored),
        },
    }
    write_json(output / "manifest.json", manifest)
    return evaluation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", required=True, type=Path)
    parser.add_argument("--distances-manifest", required=True, type=Path)
    parser.add_argument("--training-manifest", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development-preview", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        evaluation = evaluate(args)
    except (
        EvalError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    summary = {
        "development_preview": evaluation.get("development_preview", False),
        "gates": {
            name: gate["passed"] for name, gate in evaluation["gates"].items()
        },
        "overall_pass": evaluation.get("overall_pass"),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
