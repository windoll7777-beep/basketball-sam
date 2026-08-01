"""Audit training readiness of checksum-bound CBA temporal identity packages.

只读取 build_temporal_identity_benchmark.py 冻结的 benchmark package,重算全部
输入/输出 checksum,输出确定性的 fail-closed readiness report。它只审计,不训练、
不改标签、不开放任何权限:任一 Gate 失败则报告 ready=false;输入缺失、checksum
不符或格式非法时直接失败关闭,不产出 ready 报告。报告自身固定
training_allowed=false、gold_eligible=false、production_change_allowed=false、
advisory_only=true,绝不反向打开源权限。

本脚本刻意不 import 同目录其他模块:那些模块顶层依赖 cv2 等 GPU/解码库,而
readiness audit 必须能在只有标准库的纯审计环境中运行。sha256/jsonl 助手在本文件
内自实现,语义与 detect_track_atom_boundaries.sha256_file 一致。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REQUIRED_COMPETITION = "CBA"
TRAINING_SPLITS = ("train", "tune", "test")
EVAL_SPLITS = ("tune", "test")
ALLOWED_SPLITS = frozenset({"development_audit", "train", "tune", "test"})
GOLD_REVIEW_TIERS = frozenset({"independent_dual_review"})
READY_MIN_FRAMES = 8
READY_MAX_FRAMES = 16
AUDIT_ONLY_MIN_FRAMES = 4
MIN_GAMES = 3
REQUIRED_PACKAGE_OUTPUTS = ("private_pairs.jsonl", "samples.jsonl", "sequences.jsonl")
SOURCE_BINDINGS = ("evaluation", "manifest", "private_cases", "samples")
SCOPE_BINDINGS = ("report", "rows")
_FRAME_SUFFIX = re.compile(r"-f\d+$")


class AuditError(Exception):
    """输入缺失、checksum 不符或格式非法,无法审计。"""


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


def _load_json_strict(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise AuditError(f"{description} root must be a JSON object")
    return payload


def _load_rows(path: Path, description: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AuditError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError(f"{description} has an invalid JSON line") from exc
        if not isinstance(row, dict):
            raise AuditError(f"{description} rows must be JSON objects")
        rows.append(row)
    return rows


def _map_path(recorded: object, artifact_root: Path | None) -> Path:
    """把 manifest 冻结时记录的绝对路径映射到实际文件。

    记录值必须是绝对路径;提供 artifact-root 时映射为
    ``<artifact-root>/<原绝对路径去掉前导斜杠>``,用于审计保持路径结构的副本。
    """

    if not isinstance(recorded, str) or not recorded.startswith("/"):
        raise AuditError("bound path must be an absolute path string")
    if artifact_root is None:
        return Path(recorded)
    return artifact_root / recorded.lstrip("/")


def _verify_binding(
    binding: object, artifact_root: Path | None, description: str
) -> tuple[Path, str]:
    """重算 binding 指向的实际文件 sha256 并与记录值比对,不信任自报值。"""

    if not isinstance(binding, dict):
        raise AuditError(f"{description} binding is missing")
    expected = binding.get("sha256")
    if not isinstance(expected, str) or not expected:
        raise AuditError(f"{description} binding has no sha256")
    path = _map_path(binding.get("path"), artifact_root)
    if not path.is_file():
        raise AuditError(f"{description} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise AuditError(f"{description} checksum mismatch: {path}")
    return path, actual


def _load_package(package_dir: Path, artifact_root: Path | None) -> dict:
    """载入一个 package 并封闭全部 checksum;任何不符都抛 AuditError。"""

    manifest_path = package_dir / "manifest.json"
    if not package_dir.is_dir() or not manifest_path.is_file():
        raise AuditError(f"package is incomplete: {package_dir}")
    manifest = _load_json_strict(manifest_path, "package manifest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise AuditError("package manifest has no output bindings")
    for name in REQUIRED_PACKAGE_OUTPUTS:
        if name not in outputs:
            raise AuditError(f"package manifest does not bind {name}")
    for name, expected in sorted(outputs.items()):
        if not isinstance(expected, str) or not expected:
            raise AuditError(f"package output binding has no sha256: {name}")
        file = package_dir / name
        if not file.is_file() or sha256_file(file) != expected:
            raise AuditError(f"package output checksum mismatch: {name}")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise AuditError("package manifest has no input bindings")
    config_path, _ = _verify_binding(inputs.get("config"), artifact_root, "config")
    config = _load_json_strict(config_path, "package config")
    source_entries = inputs.get("sources")
    if not isinstance(source_entries, list) or not source_entries:
        raise AuditError("package manifest binds no sources")

    sources = []
    for entry in source_entries:
        if not isinstance(entry, dict):
            raise AuditError("source binding must be an object")
        game_id = entry.get("game_id")
        split = entry.get("split")
        if not isinstance(game_id, str) or not game_id or not isinstance(split, str):
            raise AuditError("every source needs a game_id and split")
        bindings = {}
        for name in SOURCE_BINDINGS:
            path, actual = _verify_binding(
                entry.get(name), artifact_root, f"source {game_id} {name}"
            )
            bindings[name] = {"path": str(path), "sha256": actual}
        scope = entry.get("sequence_scope")
        scope_bindings = None
        if scope is not None:
            if not isinstance(scope, dict):
                raise AuditError(f"source {game_id} sequence_scope must be an object")
            scope_bindings = {}
            for name in SCOPE_BINDINGS:
                path, actual = _verify_binding(
                    scope.get(name),
                    artifact_root,
                    f"source {game_id} sequence_scope {name}",
                )
                scope_bindings[name] = {"path": str(path), "sha256": actual}
        sources.append(
            {
                "bindings": bindings,
                "evaluation": _load_json_strict(
                    Path(bindings["evaluation"]["path"]),
                    f"source {game_id} evaluation",
                ),
                "game_id": game_id,
                "manifest": _load_json_strict(
                    Path(bindings["manifest"]["path"]), f"source {game_id} manifest"
                ),
                "scope_bindings": scope_bindings,
                "split": split,
            }
        )

    rows = {
        name: _load_rows(package_dir / name, f"package {name}")
        for name in REQUIRED_PACKAGE_OUTPUTS
    }
    exclusions = []
    if "private_exclusions.jsonl" in outputs:
        exclusions = _load_rows(
            package_dir / "private_exclusions.jsonl", "package private_exclusions.jsonl"
        )
    return {
        "config": config,
        "dir": package_dir,
        "exclusions": exclusions,
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "pairs": rows["private_pairs.jsonl"],
        "samples": rows["samples.jsonl"],
        "sequences": rows["sequences.jsonl"],
        "sources": sources,
    }


def _game_splits(packages: list[dict]) -> dict[str, set[str]]:
    games: dict[str, set[str]] = {}

    def add(game: object, split: object) -> None:
        if isinstance(game, str) and game and isinstance(split, str) and split:
            games.setdefault(game, set()).add(split)

    for package in packages:
        for source in package["sources"]:
            add(source["game_id"], source["split"])
        for row in package["sequences"]:
            add(row.get("game_id"), row.get("split"))
        for row in package["pairs"]:
            add(row.get("game_id"), row.get("split"))
    return games


def _pair_review_tier(pair: dict) -> str | None:
    tier = pair.get("review_tier")
    if isinstance(tier, str) and tier:
        return tier
    if pair.get("provisional_single_review") is True:
        return "provisional_single_review"
    return None


def _sample_key(row: dict) -> str | None:
    key = row.get("dataset_sample_id") or row.get("sample_id")
    return key if isinstance(key, str) and key else None


def _tracklet_of(row: dict, fallback: str) -> str:
    source = row.get("source_sample_id")
    base = source if isinstance(source, str) and source else fallback
    stripped = _FRAME_SUFFIX.sub("", base)
    return stripped or base


def _gate_cba_scope(packages: list[dict]) -> dict:
    """Gate 1:package/config/每个 source 都必须显式 competition=CBA。"""

    reasons = set()
    for package in packages:
        name = package["dir"].name
        if package["manifest"].get("competition") != REQUIRED_COMPETITION:
            reasons.add(f"package {name} manifest lacks explicit competition=CBA")
        if package["manifest"].get("schema_version") != 1:
            reasons.add(f"package {name} manifest lacks schema_version=1")
        if package["config"].get("competition") != REQUIRED_COMPETITION:
            reasons.add(f"package {name} config lacks explicit competition=CBA")
        for source in package["sources"]:
            game = source["game_id"]
            if source["manifest"].get("competition") != REQUIRED_COMPETITION:
                reasons.add(f"source {game} manifest lacks explicit competition=CBA")
            if source["evaluation"].get("competition") != REQUIRED_COMPETITION:
                reasons.add(f"source {game} evaluation lacks explicit competition=CBA")
    return {"passed": not reasons, "reasons": sorted(reasons)}


def _gate_game_splits(packages: list[dict]) -> dict:
    """Gate 2:至少 3 个按比赛隔离的 game,显式分配 train/tune/test。"""

    games = _game_splits(packages)
    reasons = set()
    for game in sorted(games):
        splits = games[game]
        if len(splits) > 1:
            reasons.add(f"game {game} appears in multiple splits: {sorted(splits)}")
        for split in sorted(splits - ALLOWED_SPLITS):
            reasons.add(f"game {game} uses unknown split {split}")
    if len(games) < MIN_GAMES:
        reasons.add(
            f"only {len(games)} game-separated games; at least {MIN_GAMES} are required"
        )
    assigned = {split for splits in games.values() for split in splits}
    for split in TRAINING_SPLITS:
        if split not in assigned:
            reasons.add(f"split {split} has no game assigned")
    return {"passed": not reasons, "reasons": sorted(reasons)}


def _gate_gold_review_tier(packages: list[dict]) -> dict:
    """Gate 3:开放训练的 split 必须达到独立双审 Gold tier。"""

    reasons = set()
    training_pairs = [
        pair
        for package in packages
        for pair in package["pairs"]
        if pair.get("split") in TRAINING_SPLITS
    ]
    if not training_pairs:
        reasons.add(
            "no train/tune/test pairs to audit; development_audit or empty splits "
            "are not training data"
        )
    tier_counts: Counter[str] = Counter()
    for pair in training_pairs:
        tier = _pair_review_tier(pair)
        if tier not in GOLD_REVIEW_TIERS:
            tier_counts[str(tier)] += 1
    for tier, count in sorted(tier_counts.items()):
        reasons.add(f"{count} training pairs have non-Gold review tier {tier}")
    for package in packages:
        for source in package["sources"]:
            if source["split"] not in TRAINING_SPLITS:
                continue
            game = source["game_id"]
            manifest = source["manifest"]
            evaluation = source["evaluation"]
            if (
                manifest.get("provisional_single_review") is True
                or evaluation.get("provisional_single_review") is True
            ):
                reasons.add(f"source {game} is provisional single review")
            if (
                manifest.get("gold_eligible") is not True
                or evaluation.get("gold_eligible") is not True
            ):
                reasons.add(
                    f"source {game} lacks the independent dual-review Gold flag"
                )
    return {"passed": not reasons, "reasons": sorted(reasons)}


def _gate_cross_split_leakage(packages: list[dict]) -> dict:
    """Gate 4:identity/sample/frame/sequence/provenance 的跨 split 泄漏。"""

    reasons = set()
    games = _game_splits(packages)
    for game in sorted(games):
        if len(games[game]) > 1:
            reasons.add(f"game {game} spans multiple splits: {sorted(games[game])}")

    sequence_split: dict[str, str] = {}
    sample_splits: dict[str, set[str]] = {}
    frames: dict[tuple[str, str], dict[str, list[int]]] = {}
    for package in packages:
        lookup = {}
        for row in package["samples"]:
            key = _sample_key(row)
            if key is not None:
                lookup[key] = row
        for sequence in package["sequences"]:
            sequence_id = sequence.get("sequence_id")
            split = sequence.get("split")
            if not isinstance(sequence_id, str) or split not in ALLOWED_SPLITS:
                reasons.add("a sequence row has an invalid sequence_id or split")
                continue
            existing = sequence_split.get(sequence_id)
            if existing is not None and existing != split:
                reasons.add(f"sequence {sequence_id} appears in multiple splits")
            sequence_split[sequence_id] = split
            game = sequence.get("game_id")
            game_splits = games.get(game, set())
            if len(game_splits) == 1 and split not in game_splits:
                reasons.add(
                    f"sequence {sequence_id} split {split} disagrees with "
                    f"game {game} assignment"
                )
            sample_ids = sequence.get("sample_ids")
            if not isinstance(sample_ids, list):
                reasons.add(f"sequence {sequence_id} has invalid sample_ids")
                continue
            for sample_id in sample_ids:
                if not isinstance(sample_id, str):
                    continue
                sample_splits.setdefault(sample_id, set()).add(split)
                row = lookup.get(sample_id)
                if row is None:
                    continue
                frame_idx = row.get("frame_idx")
                if not isinstance(frame_idx, int):
                    continue
                tracklet = _tracklet_of(row, sample_id)
                frames.setdefault((str(game), tracklet), {}).setdefault(
                    split, []
                ).append(frame_idx)

    for sample_id in sorted(sample_splits):
        splits = sample_splits[sample_id]
        if len(splits) > 1:
            reasons.add(f"sample {sample_id} leaks across splits {sorted(splits)}")

    # identity:同一人(same_identity 连接)不得跨 split。
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        root = node
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(node, node) != root:
            parent[node], node = root, parent[node]
        return root

    case_splits: dict[str, set[str]] = {}
    for package in packages:
        for pair in package["pairs"]:
            pair_split = pair.get("split")
            left = pair.get("left_sequence_id")
            right = pair.get("right_sequence_id")
            for sequence_id in (left, right):
                known = sequence_split.get(sequence_id)
                if (
                    isinstance(sequence_id, str)
                    and known is not None
                    and isinstance(pair_split, str)
                    and known != pair_split
                ):
                    reasons.add(
                        f"pair {pair.get('pair_id')} split {pair_split} crosses "
                        f"sequence {sequence_id} split {known}"
                    )
            if (
                pair.get("label") == "same_identity"
                and isinstance(left, str)
                and isinstance(right, str)
            ):
                parent[find(left)] = find(right)
            case_id = pair.get("source_case_id")
            if isinstance(case_id, str) and isinstance(pair_split, str):
                case_splits.setdefault(case_id, set()).add(pair_split)

    component_splits: dict[str, set[str]] = {}
    for sequence_id, split in sequence_split.items():
        component_splits.setdefault(find(sequence_id), set()).add(split)
    for root in sorted(component_splits):
        splits = component_splits[root]
        if len(splits) > 1:
            reasons.add(
                f"identity component rooted at {root} spans splits {sorted(splits)}"
            )
    for case_id in sorted(case_splits):
        splits = case_splits[case_id]
        if len(splits) > 1:
            reasons.add(
                f"provenance case {case_id} leaks across splits {sorted(splits)}"
            )

    # provenance:同一份 source ledger 不得绑定到多个 game 或多个 split。
    fingerprint_splits: dict[tuple[str, str], set[str]] = {}
    fingerprint_games: dict[tuple[str, str], set[str]] = {}
    for package in packages:
        for source in package["sources"]:
            fingerprint = (
                source["bindings"]["samples"]["sha256"],
                source["bindings"]["private_cases"]["sha256"],
            )
            fingerprint_splits.setdefault(fingerprint, set()).add(source["split"])
            fingerprint_games.setdefault(fingerprint, set()).add(source["game_id"])
    for fingerprint in sorted(fingerprint_splits):
        splits = fingerprint_splits[fingerprint]
        if len(splits) > 1:
            reasons.add(
                "a source ledger fingerprint is reused across splits "
                f"{sorted(splits)}"
            )
        if len(fingerprint_games[fingerprint]) > 1:
            reasons.add(
                "a source ledger fingerprint is bound to multiple games "
                f"{sorted(fingerprint_games[fingerprint])}"
            )

    # frame:同一 game 同一 tracklet 的帧区间相邻或重叠落入不同 split。
    for (game, tracklet) in sorted(frames):
        by_split = frames[(game, tracklet)]
        splits = sorted(by_split)
        for index, first in enumerate(splits):
            for second in splits[index + 1 :]:
                left_frames = by_split[first]
                right_frames = by_split[second]
                separated = (
                    max(left_frames) + 1 < min(right_frames)
                    or max(right_frames) + 1 < min(left_frames)
                )
                if not separated:
                    reasons.add(
                        f"game {game} tracklet {tracklet} frames are adjacent or "
                        f"overlap across splits {first}/{second}"
                    )
    return {"passed": not reasons, "reasons": sorted(reasons)}


def _gate_tune_test_composition(packages: list[dict]) -> dict:
    """Gate 5:tune/test 都必须同时含 same 与同队 hard-negative。"""

    reasons = set()
    detail = {}
    for split in EVAL_SPLITS:
        pairs = [
            pair
            for package in packages
            for pair in package["pairs"]
            if pair.get("split") == split
        ]
        same = sum(1 for pair in pairs if pair.get("label") == "same_identity")
        hard_negative = sum(1 for pair in pairs if pair.get("hard_negative") is True)
        detail[split] = {
            "hard_negative_pairs": hard_negative,
            "pairs": len(pairs),
            "same_identity_pairs": same,
        }
        if not pairs:
            reasons.add(f"split {split} has no pairs")
        if same == 0:
            reasons.add(f"split {split} has no same_identity pair")
        if hard_negative == 0:
            reasons.add(f"split {split} has no same-team hard-negative pair")
    return {"passed": not reasons, "reasons": sorted(reasons), "detail": detail}


def _gate_frame_readiness(packages: list[dict]) -> dict:
    """Gate 6:每侧 8-16 帧才算目标模型数据就绪;4-7 帧只可保留审计。"""

    counts = {"audit_only_4_7": 0, "ready_8_16": 0, "too_long": 0, "too_short": 0}
    for package in packages:
        for sequence in package["sequences"]:
            frame_count = sequence.get("frame_count")
            if not isinstance(frame_count, int) or frame_count < AUDIT_ONLY_MIN_FRAMES:
                counts["too_short"] += 1
            elif frame_count < READY_MIN_FRAMES:
                counts["audit_only_4_7"] += 1
            elif frame_count <= READY_MAX_FRAMES:
                counts["ready_8_16"] += 1
            else:
                counts["too_long"] += 1
    total = sum(counts.values())
    reasons = []
    if total == 0:
        reasons.append("no sequences to audit")
    if counts["audit_only_4_7"]:
        reasons.append(
            f"{counts['audit_only_4_7']} sequences have only 4-7 frames per side "
            "(audit-only; the target temporal model needs 8-16)"
        )
    if counts["too_short"]:
        reasons.append(
            f"{counts['too_short']} sequences have fewer than 4 frames per side"
        )
    if counts["too_long"]:
        reasons.append(
            f"{counts['too_long']} sequences exceed 16 frames per side"
        )
    return {
        "passed": total > 0 and counts["ready_8_16"] == total,
        "reasons": sorted(reasons),
        "detail": counts,
    }


def _gate_training_allowed_closure(packages: list[dict]) -> dict:
    """Gate 7:任一输入仍 training_allowed=false 时报告必须保持 not_ready。"""

    offenders = set()
    for package in packages:
        name = package["dir"].name
        if package["manifest"].get("training_allowed") is not True:
            offenders.add(f"package {name} manifest")
        for source in package["sources"]:
            game = source["game_id"]
            if source["manifest"].get("training_allowed") is not True:
                offenders.add(f"source {game} manifest")
            if source["evaluation"].get("training_allowed") is not True:
                offenders.add(f"source {game} evaluation")
        closed_pairs = sum(
            1 for pair in package["pairs"] if pair.get("training_allowed") is not True
        )
        if closed_pairs:
            offenders.add(f"package {name} has {closed_pairs} training-closed pairs")
    reasons = [f"{offender} does not explicitly allow training" for offender in offenders]
    return {"passed": not reasons, "reasons": sorted(reasons)}


def audit_packages(
    package_dirs: list[Path], artifact_root: Path | None = None
) -> dict:
    """审计一个或多个 checksum 封闭的 package,返回确定性 readiness report。"""

    if not package_dirs:
        raise AuditError("at least one --package is required")
    packages = [_load_package(directory, artifact_root) for directory in package_dirs]
    packages.sort(key=lambda package: str(package["dir"]))

    gates = {
        "cba_scope_and_checksum_closure": _gate_cba_scope(packages),
        "cross_split_leakage": _gate_cross_split_leakage(packages),
        "game_separated_splits": _gate_game_splits(packages),
        "gold_review_tier": _gate_gold_review_tier(packages),
        "output_hygiene_and_determinism": {
            "passed": True,
            "reasons": [],
            "detail": (
                "the output directory did not exist before this run and the "
                "report contains no timestamps or other nondeterministic fields"
            ),
        },
        "sequence_frame_readiness": _gate_frame_readiness(packages),
        "training_allowed_closure": _gate_training_allowed_closure(packages),
        "tune_test_class_composition": _gate_tune_test_composition(packages),
    }
    ready = all(gate["passed"] for gate in gates.values())

    games = _game_splits(packages)
    split_games: dict[str, int] = {}
    for splits in games.values():
        for split in splits:
            split_games[split] = split_games.get(split, 0) + 1
    all_pairs = [pair for package in packages for pair in package["pairs"]]
    summary = {
        "frame_readiness": gates["sequence_frame_readiness"]["detail"],
        "games": len(games),
        "hard_negative_pairs": sum(
            1 for pair in all_pairs if pair.get("hard_negative") is True
        ),
        "pairs": len(all_pairs),
        "samples": sum(len(package["samples"]) for package in packages),
        "sequences": sum(len(package["sequences"]) for package in packages),
        "splits": dict(sorted(split_games.items())),
        "tune_test_composition": gates["tune_test_class_composition"]["detail"],
    }
    return {
        "advisory_only": True,
        "audit_mode": "cba_temporal_identity_training_readiness",
        "gates": gates,
        "gold_eligible": False,
        "packages": [
            {
                "games": sorted(
                    {source["game_id"] for source in package["sources"]}
                ),
                "manifest_sha256": package["manifest_sha256"],
                "package": str(package["dir"]),
                "pairs": len(package["pairs"]),
                "samples": len(package["samples"]),
                "sequences": len(package["sequences"]),
            }
            for package in packages
        ],
        "production_change_allowed": False,
        "ready": ready,
        "schema_version": 1,
        "summary": summary,
        "training_allowed": False,
    }


def write_report(report: dict, output: Path) -> None:
    """写出 report 与绑定它的 manifest;调用方必须保证 output 不存在。"""

    output.mkdir(parents=True)
    report_path = output / "readiness_report.json"
    write_json(report_path, report)
    manifest = {
        "advisory_only": True,
        "audit_mode": report["audit_mode"],
        "gold_eligible": False,
        "inputs": {
            "packages": [
                {
                    "manifest_sha256": entry["manifest_sha256"],
                    "package": entry["package"],
                }
                for entry in report["packages"]
            ]
        },
        "outputs": {"readiness_report.json": sha256_file(report_path)},
        "production_change_allowed": False,
        "ready": report["ready"],
        "schema_version": 1,
        "summary": report["summary"],
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package",
        action="append",
        required=True,
        type=Path,
        help="benchmark package directory; repeat to audit several packages",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help=(
            "map absolute paths recorded in manifests to "
            "<artifact-root>/<recorded absolute path>"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output.exists():
        print(f"output already exists: {args.output}", file=sys.stderr)
        return 2
    try:
        report = audit_packages(args.package, args.artifact_root)
    except (
        AuditError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    write_report(report, args.output)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
