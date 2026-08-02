"""Build a game-separated, label-isolated temporal identity benchmark seed.

The public ledgers describe image observations and 4--8 frame sequences only.
Human identity labels, pair membership, and hard-negative annotations remain in
the private ledger.  Current development audits are deliberately ineligible for
training; this adapter freezes their shape without promoting them to Gold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from bisect_impure_track_atoms import load_json
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import sha256_file

LABELS = {"same_identity", "different_identity", "uncertain"}
ALLOWED_SPLITS = {"development_audit", "train", "tune", "test"}
TRAINING_SPLITS = {"train", "tune", "test"}
GOLD_REVIEW_TIER = "independent_dual_review"
PUBLIC_FORBIDDEN_KEYS = {
    "case_id",
    "different_identity",
    "eligible",
    "gold_eligible",
    "hard_negative",
    "identity_component_id",
    "label",
    "pair_id",
    "provisional_metric_eligible",
    "review_id",
    "same_identity",
    "uncertain",
}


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


def _stable_id(prefix: str, *parts: object) -> str:
    token = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha256(token.encode()).hexdigest()[:20]
    return f"{prefix}-{digest}"


def _bound_file(path: Path, expected_sha: object, description: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha:
        raise ValueError(f"{description} checksum mismatch")


def _validate_public_row(row: dict, description: str) -> None:
    leaked = PUBLIC_FORBIDDEN_KEYS.intersection(row)
    if leaked:
        raise ValueError(f"{description} leaks private keys: {sorted(leaked)}")


def _source_files(source: dict) -> tuple[Path, Path, Path, Path, dict, dict, str]:
    package = Path(str(source.get("package", "")))
    manifest_path = package / "manifest.json"
    samples_path = package / "samples.jsonl"
    private_cases_path = package / "private_cases.jsonl"
    private_pairs_path = package / "private_pairs.jsonl"
    evaluation_path = Path(str(source.get("evaluation", "")))
    has_cases = private_cases_path.is_file()
    has_pairs = private_pairs_path.is_file()
    if has_cases == has_pairs:
        raise ValueError(
            "source package must contain exactly one of "
            "private_cases.jsonl / private_pairs.jsonl"
        )
    ledger_kind = "private_pairs" if has_pairs else "private_cases"
    ledger_path = private_pairs_path if has_pairs else private_cases_path
    if not all(path.is_file() for path in (manifest_path, samples_path, ledger_path)):
        raise ValueError("source package is incomplete")
    if not evaluation_path.is_file():
        raise ValueError("source evaluation is missing")
    manifest = load_json(manifest_path)
    evaluation = load_json(evaluation_path)
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("source manifest has no output bindings")
    _bound_file(samples_path, outputs.get("samples.jsonl"), "source samples")
    _bound_file(
        ledger_path,
        outputs.get(f"{ledger_kind}.jsonl"),
        f"source {ledger_kind}",
    )
    inputs = evaluation.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("source evaluation has no input bindings")
    bindings = [("samples", samples_path), (ledger_kind, ledger_path)]
    if has_pairs:
        sequences_path = package / "sequences.jsonl"
        if not sequences_path.is_file():
            raise ValueError("source package is incomplete")
        _bound_file(
            sequences_path,
            outputs.get("sequences.jsonl"),
            "source sequences",
        )
        bindings.append(("sequences", sequences_path))
    for name, path in bindings:
        binding = inputs.get(name)
        if not isinstance(binding, dict) or binding.get("sha256") != sha256_file(path):
            raise ValueError(f"evaluation {name} binding mismatch")
    return (
        manifest_path,
        samples_path,
        ledger_path,
        evaluation_path,
        manifest,
        evaluation,
        ledger_kind,
    )


def _evaluation_distance(row: dict) -> float | None:
    value = row.get(
        "single_anchor_distance",
        row.get(
            "anchor_distance",
            row.get("temporal_pool_distance", row.get("identity_change_distance")),
        ),
    )
    return float(value) if isinstance(value, (int, float)) else None


def _case_distance(case_id: str, evaluation: dict) -> float:
    matches = [
        case for case in evaluation.get("cases", []) if case.get("case_id") == case_id
    ]
    if len(matches) != 1:
        raise ValueError("eligible case must have exactly one evaluation row")
    distance = _evaluation_distance(matches[0])
    if distance is None:
        raise ValueError("eligible case evaluation has no generic KPR distance")
    return distance


def _pair_distance(pair_id: str, evaluation: dict) -> float:
    matches = [
        row for row in evaluation.get("pairs", []) if row.get("pair_id") == pair_id
    ]
    if len(matches) != 1:
        raise ValueError("gold pair must have exactly one evaluation row")
    distance = _evaluation_distance(matches[0])
    if distance is None:
        raise ValueError("gold pair evaluation has no generic KPR distance")
    return distance


def _case_eligible(case: dict) -> bool:
    if "provisional_metric_eligible" in case:
        return case.get("provisional_metric_eligible") is True
    return case.get("gold_eligible") is True


def _source_review_tier(manifest: dict) -> str:
    tier = manifest.get("review_tier")
    if isinstance(tier, str) and tier:
        return tier
    if manifest.get("provisional_single_review") is True:
        return "provisional_single_review"
    return "owner_adjudicated_development"


def _sequence_scope(
    source: dict, manifest: dict
) -> tuple[dict[tuple[str, int], str | None] | None, dict | None]:
    scope = source.get("sequence_scope")
    if scope is None:
        if (
            manifest.get("provisional_single_review") is True
            or manifest.get("sequence_purity_validated") is True
            or manifest.get("review_tier") == GOLD_REVIEW_TIER
        ):
            return None, None
        raise ValueError("boundary-context source requires an identity-atom scope")
    if not isinstance(scope, dict):
        raise ValueError("sequence_scope must be an object")
    rows_path = Path(str(scope.get("rows", "")))
    report_path = Path(str(scope.get("report", "")))
    if not rows_path.is_file() or not report_path.is_file():
        raise ValueError("sequence_scope files are missing")
    rows = load_rows(rows_path)
    report = load_json(report_path)
    summary = report.get("summary")
    if (
        report.get("advisory_only") is not True
        or not isinstance(summary, dict)
        or summary.get("output_rows") != len(rows)
        or summary.get("active_gid_fields") != 0
        or summary.get("identity_eligible_rows") != 0
    ):
        raise ValueError("sequence_scope report is unsafe or inconsistent")
    mapping: dict[tuple[str, int], str | None] = {}
    atom_frames: dict[str, list[int]] = {}
    stable_rows = 0
    unknown_rows = 0
    for row in rows:
        tracklet_key = row.get("raw_tracklet_key", row.get("tracklet_key"))
        frame_idx = row.get("frame_idx")
        atom_id = row.get("track_atom_id")
        if not isinstance(tracklet_key, str) or not isinstance(frame_idx, int):
            raise ValueError("sequence_scope row has an invalid observation key")
        if atom_id is not None and not isinstance(atom_id, str):
            raise ValueError("sequence_scope row has an invalid atom ID")
        if "gid" in row or row.get("identity_eligible") is not False:
            raise ValueError("sequence_scope row exposes an active identity")
        key = (tracklet_key, frame_idx)
        if key in mapping:
            raise ValueError("sequence_scope observation key is duplicated")
        mapping[key] = atom_id
        if atom_id is None:
            unknown_rows += 1
        else:
            stable_rows += 1
            atom_frames.setdefault(atom_id, []).append(frame_idx)
    report_atoms = report.get("atoms")
    actual_atoms = [
        {
            "frame_end": max(frames),
            "frame_start": min(frames),
            "track_atom_id": atom_id,
        }
        for atom_id, frames in sorted(atom_frames.items())
    ]
    if (
        not isinstance(report_atoms, list)
        or sorted(report_atoms, key=lambda row: str(row.get("track_atom_id")))
        != actual_atoms
        or summary.get("track_atoms") != len(actual_atoms)
        or summary.get("stable_rows") != stable_rows
        or summary.get("unknown_transition_rows") != unknown_rows
    ):
        raise ValueError("sequence_scope atom inventory mismatch")
    return mapping, {
        "report": {"path": str(report_path), "sha256": sha256_file(report_path)},
        "rows": {"path": str(rows_path), "sha256": sha256_file(rows_path)},
    }


def _side_atom_ids(
    sample_ids: list[str],
    sample_lookup: dict[str, dict],
    scope: dict[tuple[str, int], str | None],
) -> set[str | None]:
    atom_ids = set()
    for sample_id in sample_ids:
        sample = sample_lookup[sample_id]
        tracklet_key = sample.get("tracklet_key")
        frame_idx = sample.get("frame_idx")
        if not isinstance(tracklet_key, str) or not isinstance(frame_idx, int):
            raise ValueError("source sample cannot join identity-atom scope")
        key = (tracklet_key, frame_idx)
        if key not in scope:
            raise ValueError("source sample is absent from identity-atom scope")
        atom_ids.add(scope[key])
    return atom_ids


def _normalize_sample(game_id: str, package: Path, row: dict) -> dict:
    _validate_public_row(row, "source sample")
    sample_id = row.get("sample_id")
    frame_idx = row.get("frame_idx")
    bbox = row.get("bbox")
    frame_path = row.get("frame_path")
    if (
        not isinstance(sample_id, str)
        or not isinstance(frame_idx, int)
        or not isinstance(bbox, list)
        or len(bbox) != 4
        or not isinstance(frame_path, str)
    ):
        raise ValueError("source sample has an invalid observation contract")
    resolved_frame = package / frame_path
    _bound_file(resolved_frame, row.get("frame_sha256"), "source frame")
    return {
        "bbox": bbox,
        "dataset_sample_id": f"{game_id}::{sample_id}",
        "detection_score": row.get("detection_score"),
        "frame_idx": frame_idx,
        "frame_sha256": row.get("frame_sha256"),
        "frame_size": row.get("frame_size"),
        "game_id": game_id,
        "source_frame_path": str(resolved_frame),
        "source_sample_id": sample_id,
    }


def _trim_sequence(
    sample_ids: list[str], sample_lookup: dict[str, dict], side: str
) -> list[str]:
    if len(sample_ids) < 4:
        return []
    ordered = sorted(
        sample_ids,
        key=lambda sample_id: (sample_lookup[sample_id]["frame_idx"], sample_id),
    )
    return ordered[-8:] if side == "left" else ordered[:8]


def _sequence_row(
    game_id: str,
    split: str,
    source_case_id: str,
    side: str,
    sample_ids: list[str],
) -> dict:
    dataset_ids = [f"{game_id}::{sample_id}" for sample_id in sample_ids]
    sequence_id = _stable_id("sequence", game_id, source_case_id, side, *dataset_ids)
    return {
        "frame_count": len(dataset_ids),
        "game_id": game_id,
        "sample_ids": dataset_ids,
        "sequence_id": sequence_id,
        "split": split,
    }


def _same_distance_max(evaluation: dict) -> float | None:
    values = []
    for row in evaluation.get("cases", []):
        if row.get("label") != "same_identity":
            continue
        distance = _evaluation_distance(row)
        if distance is not None:
            values.append(distance)
    return max(values) if values else None


def build_benchmark(config_path: Path, output: Path) -> dict:
    config = load_json(config_path)
    sources = config.get("sources")
    if (
        config.get("schema_version") != 1
        or config.get("competition") != "CBA"
        or not isinstance(sources, list)
        or not sources
    ):
        raise ValueError(
            "config must contain schema_version=1, competition=CBA, and non-empty sources"
        )
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    public_samples: dict[str, dict] = {}
    sequences: dict[str, dict] = {}
    private_pairs: list[dict] = []
    private_exclusions: list[dict] = []
    input_bindings = []
    source_summaries = []
    game_splits: dict[str, str] = {}
    source_fingerprints: set[tuple[str, str]] = set()
    exclusion_reasons: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    hard_negatives = 0
    hard_negative_candidates = 0

    for source in sources:
        game_id = source.get("game_id")
        split = source.get("split")
        if not isinstance(game_id, str) or not game_id or split not in ALLOWED_SPLITS:
            raise ValueError("every source needs a game_id and valid split")
        if game_id in game_splits:
            raise ValueError("a game may appear only once in the benchmark")
        game_splits[game_id] = split
        package = Path(str(source.get("package", "")))
        (
            manifest_path,
            samples_path,
            ledger_path,
            evaluation_path,
            manifest,
            evaluation,
            ledger_kind,
        ) = _source_files(source)
        gold_source = ledger_kind == "private_pairs"
        fingerprint = (sha256_file(samples_path), sha256_file(ledger_path))
        if fingerprint in source_fingerprints:
            raise ValueError("the same source ledgers cannot be assigned twice")
        source_fingerprints.add(fingerprint)
        if (
            manifest.get("production_change_allowed") is not False
            or manifest.get("training_allowed") is not False
            or evaluation.get("production_change_allowed") is not False
            or evaluation.get("training_allowed") is not False
        ):
            raise ValueError("development source has unsafe flags")
        if gold_source:
            if (
                manifest.get("review_tier") != GOLD_REVIEW_TIER
                or manifest.get("gold_eligible") is not True
                or evaluation.get("review_tier") != GOLD_REVIEW_TIER
                or evaluation.get("gold_eligible") is not True
            ):
                raise ValueError("gold simultaneous source has unsafe review flags")
            if split not in TRAINING_SPLITS:
                raise ValueError("gold sources require a train/tune/test split")
        elif split != "development_audit":
            raise ValueError("non-Gold sources may only use development_audit split")
        sequence_scope, scope_binding = _sequence_scope(source, manifest)

        source_samples = load_rows(samples_path)
        source_cases = load_rows(ledger_path)
        sample_lookup = {row.get("sample_id"): row for row in source_samples}
        if len(sample_lookup) != len(source_samples) or None in sample_lookup:
            raise ValueError("source sample IDs must be unique and non-null")
        source_same_max = _same_distance_max(evaluation)
        source_pairs = 0
        source_eligible = 0
        source_scope_excluded = 0
        source_short = 0
        if gold_source:
            source_sequences = load_rows(package / "sequences.jsonl")
            sequence_lookup = {
                row.get("sequence_id"): row for row in source_sequences
            }
            if (
                len(sequence_lookup) != len(source_sequences)
                or None in sequence_lookup
            ):
                raise ValueError("source sequence IDs must be unique and non-null")
            for pair in source_cases:
                case_id = pair.get("pair_id")
                label = pair.get("label")
                if (
                    not isinstance(case_id, str)
                    or not case_id
                    or label not in LABELS
                ):
                    raise ValueError("gold pair has invalid ID/label")
                if label == "uncertain":
                    raise ValueError(f"gold pair must not be uncertain: {case_id}")
                if (
                    pair.get("review_tier") != GOLD_REVIEW_TIER
                    or pair.get("gold_eligible") is not True
                ):
                    raise ValueError(f"gold pair has unsafe review flags: {case_id}")
                hard_negative = pair.get("hard_negative")
                if not isinstance(hard_negative, bool):
                    raise ValueError(
                        f"gold pair hard_negative must be boolean: {case_id}"
                    )
                if pair.get("split") != split:
                    raise ValueError(
                        f"gold pair split disagrees with source split: {case_id}"
                    )
                left_sequence = sequence_lookup.get(pair.get("left_sequence_id"))
                right_sequence = sequence_lookup.get(pair.get("right_sequence_id"))
                if left_sequence is None or right_sequence is None:
                    raise ValueError(
                        f"gold pair references an unknown sequence: {case_id}"
                    )
                left_ids = left_sequence.get("sample_ids")
                right_ids = right_sequence.get("sample_ids")
                if (
                    not isinstance(left_ids, list)
                    or not isinstance(right_ids, list)
                    or not 8 <= len(left_ids) <= 16
                    or not 8 <= len(right_ids) <= 16
                    or left_sequence.get("split") != split
                    or right_sequence.get("split") != split
                ):
                    raise ValueError(f"gold pair has an invalid sequence side: {case_id}")
                if any(
                    sample_id not in sample_lookup
                    for sample_id in left_ids + right_ids
                ):
                    raise ValueError(f"gold pair references an unknown sample: {case_id}")
                distance = _pair_distance(case_id, evaluation)
                source_eligible += 1
                hard_negative_candidates += int(hard_negative)
                left = _sequence_row(game_id, split, case_id, "left", left_ids)
                right = _sequence_row(game_id, split, case_id, "right", right_ids)
                for sequence in (left, right):
                    existing = sequences.get(sequence["sequence_id"])
                    if existing is not None and existing != sequence:
                        raise ValueError("sequence ID collision")
                    sequences[sequence["sequence_id"]] = sequence
                for source_sample_id in set(left_ids + right_ids):
                    normalized = _normalize_sample(
                        game_id, package, sample_lookup[source_sample_id]
                    )
                    dataset_sample_id = normalized["dataset_sample_id"]
                    existing = public_samples.get(dataset_sample_id)
                    if existing is not None and existing != normalized:
                        raise ValueError("dataset sample ID collision")
                    public_samples[dataset_sample_id] = normalized
                hard_negatives += int(hard_negative)
                labels[label] += 1
                source_pairs += 1
                private_pairs.append(
                    {
                        "game_id": game_id,
                        "generic_kpr_distance": distance,
                        "hard_negative": hard_negative,
                        "hard_negative_reason": (
                            pair.get("hard_negative_reason") if hard_negative else None
                        ),
                        "label": label,
                        "left_sequence_id": left["sequence_id"],
                        "pair_id": _stable_id("pair", game_id, case_id),
                        "review_tier": GOLD_REVIEW_TIER,
                        "right_sequence_id": right["sequence_id"],
                        "source_case_id": case_id,
                        "split": split,
                        "training_allowed": False,
                    }
                )
        for case in [] if gold_source else source_cases:
            case_id = case.get("case_id")
            label = case.get("label")
            if not isinstance(case_id, str) or label not in LABELS:
                raise ValueError("source private case has invalid ID/label")
            if not _case_eligible(case) or label == "uncertain":
                reason = str(case.get("exclusion_reason") or "not_metric_eligible")
                exclusion_reasons[reason] += 1
                private_exclusions.append(
                    {
                        "game_id": game_id,
                        "label": label,
                        "reason": reason,
                        "source_case_id": case_id,
                        "split": split,
                    }
                )
                continue
            source_eligible += 1
            left_ids = case.get("left_sample_ids")
            right_ids = case.get("right_sample_ids")
            if not isinstance(left_ids, list) or not isinstance(right_ids, list):
                raise ValueError("eligible case has no sequence sample IDs")
            if any(
                sample_id not in sample_lookup for sample_id in left_ids + right_ids
            ):
                raise ValueError("eligible case references an unknown sample")
            distance = _case_distance(case_id, evaluation)
            hard_negative = bool(
                label == "different_identity"
                and source_same_max is not None
                and distance <= source_same_max
            )
            hard_negative_candidates += int(hard_negative)
            left_count = len(left_ids)
            right_count = len(right_ids)
            if sequence_scope is not None:
                left_atoms = _side_atom_ids(left_ids, sample_lookup, sequence_scope)
                right_atoms = _side_atom_ids(right_ids, sample_lookup, sequence_scope)
                sides_are_pure = (
                    len(left_atoms) == 1
                    and None not in left_atoms
                    and len(right_atoms) == 1
                    and None not in right_atoms
                )
                relation_is_consistent = sides_are_pure and (
                    (label == "same_identity" and left_atoms == right_atoms)
                    or (label == "different_identity" and left_atoms != right_atoms)
                )
                if not relation_is_consistent:
                    reason = "sequence_crosses_identity_atom_boundary"
                    exclusion_reasons[reason] += 1
                    source_scope_excluded += 1
                    private_exclusions.append(
                        {
                            "game_id": game_id,
                            "generic_kpr_distance": distance,
                            "hard_negative": hard_negative,
                            "label": label,
                            "left_atom_ids": sorted(
                                "unknown" if value is None else value
                                for value in left_atoms
                            ),
                            "left_frame_count": left_count,
                            "reason": reason,
                            "right_atom_ids": sorted(
                                "unknown" if value is None else value
                                for value in right_atoms
                            ),
                            "right_frame_count": right_count,
                            "source_case_id": case_id,
                            "split": split,
                        }
                    )
                    continue
            left_ids = _trim_sequence(left_ids, sample_lookup, "left")
            right_ids = _trim_sequence(right_ids, sample_lookup, "right")
            if not left_ids or not right_ids:
                exclusion_reasons["sequence_shorter_than_4"] += 1
                source_short += 1
                private_exclusions.append(
                    {
                        "game_id": game_id,
                        "generic_kpr_distance": distance,
                        "hard_negative": hard_negative,
                        "label": label,
                        "left_frame_count": left_count,
                        "reason": "sequence_shorter_than_4",
                        "required_minimum_per_side": 4,
                        "right_frame_count": right_count,
                        "source_case_id": case_id,
                        "split": split,
                    }
                )
                continue
            left = _sequence_row(game_id, split, case_id, "left", left_ids)
            right = _sequence_row(game_id, split, case_id, "right", right_ids)
            for sequence in (left, right):
                existing = sequences.get(sequence["sequence_id"])
                if existing is not None and existing != sequence:
                    raise ValueError("sequence ID collision")
                sequences[sequence["sequence_id"]] = sequence
            used_ids = set(left_ids + right_ids)
            for source_sample_id in used_ids:
                normalized = _normalize_sample(
                    game_id, package, sample_lookup[source_sample_id]
                )
                dataset_sample_id = normalized["dataset_sample_id"]
                existing = public_samples.get(dataset_sample_id)
                if existing is not None and existing != normalized:
                    raise ValueError("dataset sample ID collision")
                public_samples[dataset_sample_id] = normalized

            hard_negatives += int(hard_negative)
            labels[label] += 1
            source_pairs += 1
            private_pairs.append(
                {
                    "game_id": game_id,
                    "generic_kpr_distance": distance,
                    "hard_negative": hard_negative,
                    "hard_negative_reason": (
                        "generic_kpr_overlap_different" if hard_negative else None
                    ),
                    "label": label,
                    "left_sequence_id": left["sequence_id"],
                    "pair_id": _stable_id("pair", game_id, case_id),
                    "review_tier": _source_review_tier(manifest),
                    "right_sequence_id": right["sequence_id"],
                    "source_case_id": case_id,
                    "split": split,
                    "training_allowed": False,
                }
            )
        source_summaries.append(
            {
                "eligible_before_length_gate": source_eligible,
                "excluded_by_length": source_short,
                "game_id": game_id,
                "pairs": source_pairs,
                "excluded_by_identity_scope": source_scope_excluded,
                "split": split,
            }
        )
        source_binding = {
            "evaluation": {
                "path": str(evaluation_path),
                "sha256": sha256_file(evaluation_path),
            },
            "game_id": game_id,
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            "private_cases": {
                "path": str(ledger_path),
                "sha256": sha256_file(ledger_path),
            },
            "samples": {
                "path": str(samples_path),
                "sha256": sha256_file(samples_path),
            },
            "split": split,
        }
        if scope_binding is not None:
            source_binding["sequence_scope"] = scope_binding
        input_bindings.append(source_binding)

    public_rows = sorted(
        public_samples.values(), key=lambda row: row["dataset_sample_id"]
    )
    sequence_rows = sorted(sequences.values(), key=lambda row: row["sequence_id"])
    private_pairs.sort(key=lambda row: row["pair_id"])
    private_exclusions.sort(
        key=lambda row: (row["game_id"], row["source_case_id"], row["reason"])
    )
    for row in public_rows + sequence_rows:
        _validate_public_row(row, "benchmark public ledger")

    output.mkdir(parents=True)
    samples_output = output / "samples.jsonl"
    sequences_output = output / "sequences.jsonl"
    pairs_output = output / "private_pairs.jsonl"
    exclusions_output = output / "private_exclusions.jsonl"
    write_jsonl(samples_output, public_rows)
    write_jsonl(sequences_output, sequence_rows)
    write_jsonl(pairs_output, private_pairs)
    write_jsonl(exclusions_output, private_exclusions)
    manifest = {
        "advisory_only": True,
        "competition": "CBA",
        "dataset_mode": "cross_game_temporal_identity_benchmark_seed",
        "gold_eligible": False,
        "inputs": {
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
            "sources": sorted(input_bindings, key=lambda row: row["game_id"]),
        },
        "outputs": {
            "private_pairs.jsonl": sha256_file(pairs_output),
            "private_exclusions.jsonl": sha256_file(exclusions_output),
            "samples.jsonl": sha256_file(samples_output),
            "sequences.jsonl": sha256_file(sequences_output),
        },
        "policy": {
            "game_separation": "one game_id may appear in exactly one split",
            "labels": "private_pairs only; never exposed in public GPU ledgers",
            "sequence_length": "4-8 observations per side; 8-16 per pair",
            "training_gate": "current development audits cannot enter training",
            "unknown_uncertain": "excluded without relabeling",
        },
        "production_change_allowed": False,
        "schema_version": 1,
        "summary": {
            "exclusion_reasons": dict(sorted(exclusion_reasons.items())),
            "games": len(game_splits),
            "hard_negative_pairs": hard_negatives,
            "hard_negative_candidates_before_length_gate": hard_negative_candidates,
            "labels": dict(sorted(labels.items())),
            "pairs": len(private_pairs),
            "samples": len(public_rows),
            "sequences": len(sequence_rows),
            "sources": sorted(source_summaries, key=lambda row: row["game_id"]),
            "splits": dict(sorted(Counter(game_splits.values()).items())),
        },
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_benchmark(args.config, args.output)
    except (
        FileNotFoundError,
        FileExistsError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
