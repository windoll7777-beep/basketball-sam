"""Audit whether frozen CBA evidence can evaluate automatic identity stages.

The audit separates four questions that were previously conflated:

* purity/splitter evaluation inside one raw track;
* connector evaluation across distinct raw tracks;
* named player identity evaluation;
* court-space evidence ablation.

It is deliberately standard-library only and fail-closed.  Invalid bindings
produce no output.  A valid but incomplete benchmark writes a deterministic
report and exits 1; only a benchmark ready for every promotion layer exits 0.
The audit never reads a path containing ``test10``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name(
    "automatic_identity_purity_benchmark_config.json"
)
MIN_GAME_DISJOINT_GAMES = 3
COURT_H_SOURCES = {
    "anchored",
    "flowed",
    "held",
    "interpolated",
    "sampled",
    "representative_fallback",
}


class ReadinessError(RuntimeError):
    """An input is missing, malformed, unbound, or violates the audit scope."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, description: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReadinessError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise ReadinessError(f"{description} root must be a JSON object")
    return value


def _read_jsonl(path: Path, description: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReadinessError(f"{description} is unreadable: {exc}") from exc
    rows = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReadinessError(
                f"{description} line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise ReadinessError(
                f"{description} line {line_number} must be a JSON object"
            )
        rows.append(row)
    return rows


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _reject_test10(value: object, description: str) -> None:
    if "test10" in str(value).lower():
        raise ReadinessError(f"sealed test10 is forbidden in {description}: {value}")


def _resolve(repo_root: Path, recorded: object, description: str) -> Path:
    if not isinstance(recorded, str) or not recorded:
        raise ReadinessError(f"{description} path is missing")
    _reject_test10(recorded, description)
    path = Path(recorded)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _verify_file(
    repo_root: Path, binding: object, description: str
) -> tuple[Path, str]:
    if not isinstance(binding, dict):
        raise ReadinessError(f"{description} binding is missing")
    path = _resolve(repo_root, binding.get("path"), description)
    expected = binding.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ReadinessError(f"{description} binding has no valid sha256")
    if not path.is_file():
        raise ReadinessError(f"{description} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ReadinessError(f"{description} checksum mismatch: {path}")
    return path, actual


def _raw_track_key(row: dict) -> str | None:
    for key in (
        "source_tracklet_key",
        "raw_tracklet_key",
        "source_tracklet_id",
        "tracklet_key",
    ):
        value = row.get(key)
        if value is not None:
            return str(value)
    return None


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _named_identity(row: dict) -> object | None:
    for key in (
        "named_identity_id",
        "global_person_id",
        "player_id",
        "jersey_number",
    ):
        value = row.get(key)
        if value is not None:
            return value
    return None


def _team_value(row: dict) -> str | None:
    for key in ("team_id", "source_team", "team"):
        value = row.get(key)
        if value is None:
            continue
        normalized = str(value).strip().upper()
        if normalized not in {"", "NONE", "NULL", "U", "UNKNOWN", "OUTLIER"}:
            return normalized
    return None


def _court_with_provenance(row: dict) -> bool:
    if not (_finite_number(row.get("court_x")) and _finite_number(row.get("court_y"))):
        return False
    source = row.get("h_source")
    region = row.get("court_region")
    return (
        isinstance(source, str)
        and source in COURT_H_SOURCES
    ) or (isinstance(region, str) and region not in {"", "unknown"})


def _join_key(row: dict, description: str) -> tuple[int, int, int]:
    try:
        return (
            int(row["shot_id"]),
            int(row["tracklet_id"]),
            int(row["frame_idx"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReadinessError(f"{description} has invalid join key") from exc


def _audit_court_evidence(
    repo_root: Path,
    entries: object,
    gold: list[dict],
) -> dict[str, dict]:
    """Bind standalone v46 advisory packages to Gold observations by exact key."""
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise ReadinessError("court_evidence must be a list")
    gold_by_game = {row["game"]: row for row in gold}
    audited: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ReadinessError("court evidence entry must be an object")
        game = str(entry.get("game", ""))
        _reject_test10(game, "court evidence game")
        if game not in gold_by_game:
            raise ReadinessError(f"court evidence has no matching Gold game: {game}")
        if game in audited:
            raise ReadinessError(f"duplicate court evidence game: {game}")
        package = _resolve(repo_root, entry.get("package"), f"{game} court package")
        manifest_path = package / "manifest.json"
        expected_manifest = entry.get("manifest_sha256")
        if (
            not isinstance(expected_manifest, str)
            or not manifest_path.is_file()
            or sha256_file(manifest_path) != expected_manifest
        ):
            raise ReadinessError(f"{game} court manifest checksum mismatch")
        manifest = _read_json(manifest_path, f"{game} court manifest")
        required_flags = {
            "advisory_only": True,
            "gold_eligible": False,
            "production_change_allowed": False,
            "training_allowed": False,
            "test10_opened": False,
        }
        for key, value in required_flags.items():
            if manifest.get(key) is not value:
                raise ReadinessError(f"{game} court manifest {key} must be {value!r}")
        if manifest.get("game") != game:
            raise ReadinessError(f"{game} court manifest game mismatch")
        output_sha = (manifest.get("outputs") or {}).get("tracklets_court.jsonl")
        rows_path = package / "tracklets_court.jsonl"
        if (
            not isinstance(output_sha, str)
            or not rows_path.is_file()
            or sha256_file(rows_path) != output_sha
        ):
            raise ReadinessError(f"{game} court rows checksum mismatch")
        court_rows = _read_jsonl(rows_path, f"{game} court rows")
        court_index: dict[tuple[int, int, int], dict] = {}
        for row in court_rows:
            key = _join_key(row, f"{game} court row")
            if key in court_index:
                raise ReadinessError(f"{game} court rows contain duplicate join key")
            source = row.get("h_source")
            if not isinstance(source, str) or source not in COURT_H_SOURCES | {
                "unavailable"
            }:
                raise ReadinessError(f"{game} court row has invalid h_source")
            court_index[key] = row

        gold_path = Path(
            gold_by_game[game]["bindings"]["component_tracklets.jsonl"]["path"]
        )
        gold_rows = _read_jsonl(gold_path, f"{game} Gold rows for court join")
        assigned = [
            row for row in gold_rows if row.get("identity_component_id") is not None
        ]
        matched = 0
        usable = 0
        source_counts: collections.Counter[str] = collections.Counter()
        for row in assigned:
            key = _join_key(row, f"{game} Gold row")
            court_row = court_index.get(key)
            if court_row is None:
                raise ReadinessError(f"{game} Gold row has no exact court match: {key}")
            matched += 1
            source_counts[str(court_row["h_source"])] += 1
            usable += int(_court_with_provenance(court_row))
        audited[game] = {
            "bindings": {
                "manifest": {
                    "path": str(manifest_path),
                    "sha256": expected_manifest,
                },
                "tracklets_court.jsonl": {
                    "path": str(rows_path),
                    "sha256": output_sha,
                },
            },
            "gold_observations_matched": matched,
            "gold_observations_with_usable_court": usable,
            "h_source_counts": dict(sorted(source_counts.items())),
            "package_rows": len(court_rows),
        }
    return audited


def _audit_owner_connector_gold(
    repo_root: Path, binding: object
) -> dict | None:
    """Validate frozen owner-single-review cross-raw development Gold."""
    if binding is None:
        return None
    if not isinstance(binding, dict):
        raise ReadinessError("connector_gold binding must be an object")
    package = _resolve(repo_root, binding.get("package"), "connector Gold package")
    manifest_path = package / "manifest.json"
    expected_manifest = binding.get("manifest_sha256")
    if (
        not isinstance(expected_manifest, str)
        or not manifest_path.is_file()
        or sha256_file(manifest_path) != expected_manifest
    ):
        raise ReadinessError("connector Gold manifest checksum mismatch")
    manifest = _read_json(manifest_path, "connector Gold manifest")
    expected_contract = {
        "competition": "CBA",
        "development_gold_eligible": True,
        "evaluation_allowed": True,
        "global_candidate_universe_complete": False,
        "independent_dual_review": False,
        "production_change_allowed": False,
        "review_tier": "owner_single_review",
        "schema_version": 1,
        "test10_opened": False,
        "training_allowed": False,
    }
    for key, value in expected_contract.items():
        if manifest.get(key) != value:
            raise ReadinessError(f"connector Gold manifest {key} mismatch")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ReadinessError("connector Gold manifest has no outputs")
    reviewed_path = package / "reviewed_relations.jsonl"
    reviewed_sha = outputs.get("reviewed_relations.jsonl")
    if (
        not isinstance(reviewed_sha, str)
        or not reviewed_path.is_file()
        or sha256_file(reviewed_path) != reviewed_sha
    ):
        raise ReadinessError("connector Gold reviewed relations checksum mismatch")
    rows = _read_jsonl(reviewed_path, "connector Gold reviewed relations")
    seen = set()
    labels: collections.Counter[str] = collections.Counter()
    per_game: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    excluded = 0
    for row in rows:
        review_id = row.get("review_id")
        if not isinstance(review_id, str) or review_id in seen:
            raise ReadinessError("connector Gold has invalid or duplicate review_id")
        seen.add(review_id)
        game = row.get("game")
        _reject_test10(game, "connector Gold game")
        if row.get("review_tier") != "owner_single_review":
            raise ReadinessError("connector Gold row review_tier mismatch")
        if row.get("left_raw_track_key") == row.get("right_raw_track_key"):
            raise ReadinessError("connector Gold relation does not span raw tracks")
        if row.get("evaluation_eligible") is True:
            label = row.get("label")
            if label not in {"same_identity", "different_identity"}:
                raise ReadinessError("connector Gold eligible row has invalid label")
            labels[str(label)] += 1
            per_game[str(game)][str(label)] += 1
        else:
            excluded += 1
    summary = manifest.get("summary")
    expected_labels = (summary or {}).get("eligible_owner_reviewed_labels")
    if dict(sorted(labels.items())) != expected_labels:
        raise ReadinessError("connector Gold eligible label counts drifted")
    if excluded != (summary or {}).get("excluded_owner_reviewed_pairs"):
        raise ReadinessError("connector Gold excluded count drifted")
    return {
        "bindings": {
            "manifest": {
                "path": str(manifest_path),
                "sha256": expected_manifest,
            },
            "reviewed_relations.jsonl": {
                "path": str(reviewed_path),
                "sha256": reviewed_sha,
            },
        },
        "candidate_universe_complete_within_frozen_feature_scope": True,
        "different_identity_pairs": labels["different_identity"],
        "excluded_pairs": excluded,
        "global_candidate_universe_complete": False,
        "per_game": {
            game: dict(sorted(counts.items()))
            for game, counts in sorted(per_game.items())
        },
        "review_tier": "owner_single_review",
        "same_identity_pairs": labels["same_identity"],
    }


def _box_iou(left: dict, right: dict) -> float:
    width = max(
        0.0,
        min(float(left["x2"]), float(right["x2"]))
        - max(float(left["x1"]), float(right["x1"])),
    )
    height = max(
        0.0,
        min(float(left["y2"]), float(right["y2"]))
        - max(float(left["y1"]), float(right["y1"])),
    )
    intersection = width * height
    left_area = max(0.0, float(left["x2"]) - float(left["x1"])) * max(
        0.0, float(left["y2"]) - float(left["y1"])
    )
    right_area = max(0.0, float(right["x2"]) - float(right["x1"])) * max(
        0.0, float(right["y2"]) - float(right["y1"])
    )
    return intersection / max(1.0, left_area + right_area - intersection)


def _normalized_center_distance(left: dict, right: dict) -> float:
    left_x = (float(left["x1"]) + float(left["x2"])) / 2
    left_y = (float(left["y1"]) + float(left["y2"])) / 2
    right_x = (float(right["x1"]) + float(right["x2"])) / 2
    right_y = (float(right["y1"]) + float(right["y2"])) / 2
    height = max(
        1.0,
        (
            float(left["y2"])
            - float(left["y1"])
            + float(right["y2"])
            - float(right["y1"])
        )
        / 2,
    )
    return math.hypot(left_x - right_x, left_y - right_y) / height


def _audit_gold_game(repo_root: Path, entry: dict) -> dict:
    game = str(entry.get("game", ""))
    if not game:
        raise ReadinessError("Gold entry has no game")
    _reject_test10(game, "Gold game")
    package = _resolve(repo_root, entry.get("package"), f"{game} Gold package")
    manifest_path = package / "manifest.json"
    expected_manifest = entry.get("manifest_sha256")
    if not manifest_path.is_file() or sha256_file(manifest_path) != expected_manifest:
        raise ReadinessError(f"{game} Gold manifest checksum mismatch")
    manifest = _read_json(manifest_path, f"{game} Gold manifest")
    if manifest.get("review_tier") != "independent_dual_review":
        raise ReadinessError(f"{game} is not independent dual-review Gold")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ReadinessError(f"{game} Gold manifest has no outputs")
    files = {}
    for name in ("component_tracklets.jsonl", "identity_components.json"):
        path = package / name
        expected = outputs.get(name)
        if not path.is_file() or not isinstance(expected, str):
            raise ReadinessError(f"{game} Gold output is missing: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ReadinessError(f"{game} Gold output checksum mismatch: {name}")
        files[name] = {"path": str(path), "sha256": actual}

    rows = _read_jsonl(package / "component_tracklets.jsonl", f"{game} Gold rows")
    component_payload = _read_json(
        package / "identity_components.json", f"{game} identity components"
    )
    components = component_payload.get("components")
    if not isinstance(components, list):
        raise ReadinessError(f"{game} identity components must be a list")

    assigned = [row for row in rows if row.get("identity_component_id") is not None]
    expected = entry.get("expected")
    observed = {
        "assigned_observations": len(assigned),
        "components": len(components),
        "observations": len(rows),
        "unknown_observations": len(rows) - len(assigned),
    }
    if observed != expected:
        raise ReadinessError(f"{game} Gold cardinality drift: {observed} != {expected}")

    component_to_raw: dict[str, set[str]] = collections.defaultdict(set)
    raw_to_component: dict[str, set[str]] = collections.defaultdict(set)
    frame_members: dict[int, dict[tuple[str, str], dict]] = collections.defaultdict(dict)
    named_rows = 0
    team_rows = 0
    court_rows = 0
    for row in assigned:
        component = str(row["identity_component_id"])
        raw = _raw_track_key(row)
        if raw is None:
            raise ReadinessError(f"{game} assigned Gold row has no raw-track key")
        component_to_raw[component].add(raw)
        raw_to_component[raw].add(component)
        frame_members[int(row["frame_idx"])][(raw, component)] = row
        named_rows += int(_named_identity(row) is not None)
        team_rows += int(_team_value(row) is not None)
        court_rows += int(_court_with_provenance(row))

    component_ids = {str(row.get("identity_component_id")) for row in components}
    if component_ids != set(component_to_raw):
        raise ReadinessError(f"{game} component summary/observation IDs disagree")

    simultaneous_unfiltered_pairs = set()
    simultaneous_spatially_separate_pairs = set()
    for members in frame_members.values():
        ordered = sorted(members.items())
        for left_index, ((left_raw, left_component), left_row) in enumerate(ordered):
            for (right_raw, right_component), right_row in ordered[left_index + 1 :]:
                if left_raw == right_raw or left_component == right_component:
                    continue
                pair = tuple(sorted((left_component, right_component)))
                simultaneous_unfiltered_pairs.add(pair)
                if (
                    _box_iou(left_row, right_row) <= 0.10
                    and _normalized_center_distance(left_row, right_row) >= 0.50
                ):
                    simultaneous_spatially_separate_pairs.add(pair)

    return {
        "bindings": {
            "manifest": {"path": str(manifest_path), "sha256": expected_manifest},
            **files,
        },
        "component_spanning_raw_tracks": sum(
            len(raws) > 1 for raws in component_to_raw.values()
        ),
        "components": len(components),
        "court_observations_with_provenance": court_rows,
        "game": game,
        "impure_raw_tracks": sum(
            len(component_ids_for_raw) > 1
            for component_ids_for_raw in raw_to_component.values()
        ),
        "named_identity_observations": named_rows,
        "observations": len(rows),
        "assigned_observations": len(assigned),
        "raw_tracks": len(raw_to_component),
        "simultaneous_cross_raw_component_pairs_unfiltered": len(
            simultaneous_unfiltered_pairs
        ),
        "simultaneous_cross_raw_spatially_separate_different_component_pairs": len(
            simultaneous_spatially_separate_pairs
        ),
        "team_observations": team_rows,
        "unknown_observations": len(rows) - len(assigned),
    }


def _pair_track_keys(row: dict) -> tuple[str | None, str | None]:
    left = row.get("left_tracklet_key")
    right = row.get("right_tracklet_key")
    if left is None and isinstance(row.get("left"), dict):
        left = row["left"].get("tracklet_key")
    if right is None and isinstance(row.get("right"), dict):
        right = row["right"].get("tracklet_key")
    common = row.get("tracklet_key")
    if left is None:
        left = common
    if right is None:
        right = common
    return (
        str(left) if left is not None else None,
        str(right) if right is not None else None,
    )


def _audit_temporal(repo_root: Path, config: dict) -> dict:
    ledger_path, ledger_sha = _verify_file(
        repo_root, config.get("ledger"), "temporal ledger"
    )
    held_path, held_sha = _verify_file(
        repo_root, config.get("held"), "questionable held list"
    )
    rows = _read_jsonl(ledger_path, "temporal ledger")
    held_payload = _read_json(held_path, "questionable held list")
    held_rows = held_payload.get("pairs")
    if not isinstance(held_rows, list):
        raise ReadinessError("questionable held list has no pairs")
    held_ids = {str(row.get("pair")) for row in held_rows}
    if len(held_ids) != len(held_rows):
        raise ReadinessError("questionable held list contains duplicate pair IDs")

    pair_ids = set()
    clean = []
    for row in rows:
        game = row.get("game")
        review_id = row.get("review_id")
        if not isinstance(game, str) or not isinstance(review_id, str):
            raise ReadinessError("temporal pair has no game/review_id")
        _reject_test10(game, "temporal game")
        pair_id = f"{game}::{review_id}"
        if pair_id in pair_ids:
            raise ReadinessError(f"duplicate temporal pair: {pair_id}")
        pair_ids.add(pair_id)
        if pair_id not in held_ids:
            clean.append(row)
    if not held_ids <= pair_ids:
        raise ReadinessError("questionable held list references an unknown pair")
    if len(rows) != config.get("total_pairs"):
        raise ReadinessError("temporal total pair cardinality drift")
    if len(clean) != config.get("clean_pairs") or len(held_ids) != config.get("held_pairs"):
        raise ReadinessError("temporal clean/held cardinality drift")

    labels = collections.Counter(str(row.get("label")) for row in clean)
    if set(labels) - {"same_identity", "different_identity"}:
        raise ReadinessError(f"temporal ledger has invalid labels: {sorted(labels)}")
    cross_raw = collections.Counter()
    missing_track_keys = 0
    per_game = collections.Counter()
    for row in clean:
        left, right = _pair_track_keys(row)
        if left is None or right is None:
            missing_track_keys += 1
        elif left != right:
            cross_raw[str(row["label"])] += 1
        per_game[str(row["game"])] += 1
    return {
        "bindings": {
            "held": {"path": str(held_path), "sha256": held_sha},
            "ledger": {"path": str(ledger_path), "sha256": ledger_sha},
        },
        "clean_labels": dict(sorted(labels.items())),
        "clean_pairs": len(clean),
        "cross_raw_different_pairs": cross_raw["different_identity"],
        "cross_raw_same_pairs": cross_raw["same_identity"],
        "games": dict(sorted(per_game.items())),
        "held_semantics": "questionable_diagnostics_excluded_from_scores",
        "missing_track_keys": missing_track_keys,
        "questionable_held_pairs": len(held_ids),
        "total_pairs": len(rows),
    }


def _gate(passed: bool, reasons: list[str], evidence: dict) -> dict:
    return {"evidence": evidence, "passed": passed, "reasons": reasons}


def audit_benchmark(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "config path")
    config = _read_json(config_path, "benchmark config")
    if config.get("test10_opened") is not False:
        raise ReadinessError("config must state test10_opened=false")
    benchmark_config = config
    gold_config_binding = config.get("gold_config")
    gold_config_record = None
    if gold_config_binding is not None:
        gold_config_path, gold_config_sha = _verify_file(
            repo_root, gold_config_binding, "Gold regression config"
        )
        benchmark_config = _read_json(gold_config_path, "Gold regression config")
        if benchmark_config.get("test10_opened") is not False:
            raise ReadinessError("Gold regression config must state test10_opened=false")
        gold_config_record = {
            "path": str(gold_config_path),
            "sha256": gold_config_sha,
        }
    gold_entries = benchmark_config.get("gold_games")
    if not isinstance(gold_entries, list) or not gold_entries:
        raise ReadinessError("config binds no Gold games")
    gold = [_audit_gold_game(repo_root, entry) for entry in gold_entries]
    temporal_config = benchmark_config.get("temporal")
    if not isinstance(temporal_config, dict):
        raise ReadinessError("config binds no temporal evidence")
    temporal = _audit_temporal(repo_root, temporal_config)
    court_evidence = _audit_court_evidence(
        repo_root, config.get("court_evidence"), gold
    )
    connector_gold = _audit_owner_connector_gold(
        repo_root, config.get("connector_gold")
    )

    game_count = len(gold)
    component_count = sum(row["components"] for row in gold)
    assigned_count = sum(row["assigned_observations"] for row in gold)
    spanning_components = sum(row["component_spanning_raw_tracks"] for row in gold)
    simultaneous_different = sum(
        row[
            "simultaneous_cross_raw_spatially_separate_different_component_pairs"
        ]
        for row in gold
    )
    named_rows = sum(row["named_identity_observations"] for row in gold)
    team_rows = sum(row["team_observations"] for row in gold)
    if court_evidence:
        court_rows = sum(
            row["gold_observations_with_usable_court"]
            for row in court_evidence.values()
        )
        court_games = sum(
            row["gold_observations_with_usable_court"] > 0
            for row in court_evidence.values()
        )
    else:
        court_rows = sum(row["court_observations_with_provenance"] for row in gold)
        court_games = sum(
            row["court_observations_with_provenance"] > 0 for row in gold
        )
    named_games = sum(row["named_identity_observations"] > 0 for row in gold)
    team_games = sum(row["team_observations"] > 0 for row in gold)

    clean_labels = temporal["clean_labels"]
    purity_reasons = []
    if game_count < MIN_GAME_DISJOINT_GAMES:
        purity_reasons.append(
            f"only {game_count} Gold games; need at least {MIN_GAME_DISJOINT_GAMES}"
        )
    if component_count == 0 or assigned_count == 0:
        purity_reasons.append("Gold has no assigned identity components")
    for label in ("same_identity", "different_identity"):
        if clean_labels.get(label, 0) == 0:
            purity_reasons.append(f"clean temporal ledger has no {label} pairs")

    connector_reasons = []
    cross_same = (
        connector_gold["same_identity_pairs"]
        if connector_gold is not None
        else temporal["cross_raw_same_pairs"] + spanning_components
    )
    cross_different = (
        connector_gold["different_identity_pairs"]
        if connector_gold is not None
        else temporal["cross_raw_different_pairs"] + simultaneous_different
    )
    if cross_same == 0:
        connector_reasons.append("no Gold same-identity relation spans distinct raw tracks")
    if cross_different == 0:
        connector_reasons.append("no scored different-identity pair spans distinct raw tracks")

    named_reasons = []
    if named_rows == 0:
        named_reasons.append("Gold observations have no jersey/player identity binding")
    if named_games < MIN_GAME_DISJOINT_GAMES:
        named_reasons.append(
            f"named identity evidence covers {named_games} games; need at least "
            f"{MIN_GAME_DISJOINT_GAMES}"
        )

    team_reasons = []
    if team_rows == 0:
        team_reasons.append("bound Gold observations have no usable team evidence")
    if team_games < MIN_GAME_DISJOINT_GAMES:
        team_reasons.append(
            f"team evidence covers {team_games} games; need at least "
            f"{MIN_GAME_DISJOINT_GAMES}"
        )

    court_reasons = []
    if court_rows == 0:
        court_reasons.append("bound Gold observations have no court coordinates with provenance")
    if court_games < MIN_GAME_DISJOINT_GAMES:
        court_reasons.append(
            f"court evidence covers {court_games} games; need at least "
            f"{MIN_GAME_DISJOINT_GAMES}"
        )

    gates = {
        "court_evidence_ready": _gate(
            not court_reasons,
            court_reasons,
            {"games": court_games, "observations": court_rows},
        ),
        "named_identity_ready": _gate(
            not named_reasons,
            named_reasons,
            {"games": named_games, "observations": named_rows},
        ),
        "purity_ready": _gate(
            not purity_reasons,
            purity_reasons,
            {
                "assigned_observations": assigned_count,
                "clean_labels": clean_labels,
                "components": component_count,
                "games": game_count,
            },
        ),
        "real_cross_track_connector_ready": _gate(
            not connector_reasons,
            connector_reasons,
            (
                {
                    "global_candidate_universe_complete": False,
                    "owner_single_review_different_pairs": connector_gold[
                        "different_identity_pairs"
                    ],
                    "owner_single_review_excluded_pairs": connector_gold[
                        "excluded_pairs"
                    ],
                    "owner_single_review_same_pairs": connector_gold[
                        "same_identity_pairs"
                    ],
                    "review_tier": connector_gold["review_tier"],
                    "scope": "frozen_feature_evidenced_cross_raw_candidate_universe",
                }
                if connector_gold is not None
                else {
                    "component_spanning_raw_tracks": spanning_components,
                    "cross_raw_different_pairs": temporal[
                        "cross_raw_different_pairs"
                    ],
                    "cross_raw_same_pairs": temporal["cross_raw_same_pairs"],
                    "simultaneous_cross_raw_spatially_separate_different_component_pairs": (
                        simultaneous_different
                    ),
                }
            ),
        ),
        "team_evidence_ready": _gate(
            not team_reasons,
            team_reasons,
            {"games": team_games, "observations": team_rows},
        ),
    }
    all_ready = all(gate["passed"] for gate in gates.values())
    return {
        "advisory_only": True,
        "benchmark": {
            "connector_gold": connector_gold,
            "court_evidence": court_evidence,
            "gold_games": gold,
            "temporal": temporal,
        },
        "config": {
            "gold_config": gold_config_record,
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "gates": gates,
        "gold_eligible": False,
        "production_change_allowed": False,
        "production_promotion_ready": all_ready,
        "proxy_connector_bakeoff_allowed": gates["purity_ready"]["passed"],
        "proxy_only_until_real_cross_track_gold": not gates[
            "real_cross_track_connector_ready"
        ]["passed"],
        "schema_version": 1,
        "splitter_bakeoff_ready": gates["purity_ready"]["passed"],
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        _reject_test10(args.output, "output path")
        if args.output.exists():
            raise ReadinessError(f"output already exists: {args.output}")
        config_path = args.config.resolve()
        repo_root = args.repo_root.resolve()
        report = audit_benchmark(config_path, repo_root)
        args.output.mkdir(parents=True)
        report_path = args.output / "readiness_report.json"
        _write_json(report_path, report)
        manifest = {
            "advisory_only": True,
            "inputs": {"config": report["config"]},
            "outputs": {"readiness_report.json": sha256_file(report_path)},
            "production_change_allowed": False,
            "production_promotion_ready": report["production_promotion_ready"],
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
        }
        _write_json(args.output / "manifest.json", manifest)
        print(
            "automatic identity benchmark readiness: "
            f"promotion_ready={report['production_promotion_ready']}",
            flush=True,
        )
        return 0 if report["production_promotion_ready"] else 1
    except ReadinessError as exc:
        print(f"benchmark readiness audit failed closed: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
