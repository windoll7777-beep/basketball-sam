"""Build a blind role Gold review package (dry-run, format verification only).

This builder closes the *role* evidence gap described in SESSION_HANDOFF
section 7 Phase A1 and the role Gold design note: the existing 7-game CBA
component Gold proves raw-track purity but carries no player/non-player/role
label, so a referee or sideline figure can still slip into the automatic
identity tier.  The package lets a single owner reviewer blind-judge role for a
stratified sample of observations.

Discipline enforced here (mirrors the cross-track builder contract):

* every frozen input (Gold manifest, team evidence, deterministic features,
  review template) is checksum-bound;
* the public review page hides game / raw track / component / team / LR /
  number / source path — owner sees only role-relevant, de-identified evidence;
* team / LR / detector class are *ordering and evidence* only, never a label
  and never a hard filter while team/role is the module being fixed;
* the package is ``advisory_only=true`` / ``gold_eligible=false`` /
  ``production_change_allowed=false`` / ``training_allowed=false`` /
  ``competition=CBA`` / ``review_tier=owner_single_review``;
* test10 is rejected anywhere it appears;
* the output directory must not already exist (no overwrite of evidence).

This first version produces a *format-verification* package: it emits evidence
JSON + a private manifest + an HTML page, but does not materialize video crops.
Materializing crops is a separate, versioned, GPU/checksum step left for a
later batch once the schema has been confirmed leak-free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from build_simple_atom_review import write_evidence_crop
from detect_track_atom_boundaries import sha256_file
from role_evidence import (
    MISSING,
    RoleEvidenceReport,
    build_role_evidence,
    load_jsonl,
)

TEMPLATE_PATH = Path(__file__).with_name("role_review_template.html")
LABELS = ("player_candidate", "non_player_candidate", "unknown")
COMPETITION = "CBA"


class RoleReviewError(RuntimeError):
    """A frozen input is invalid, incomplete, or has drifted."""


def _read_json(path: Path, description: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RoleReviewError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise RoleReviewError(f"{description} root must be a JSON object")
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _reject_test10(value: object, description: str) -> None:
    if "test10" in str(value).lower():
        raise RoleReviewError(f"sealed test10 is forbidden in {description}: {value}")


def _resolve(repo_root: Path, recorded: object, description: str) -> Path:
    if not isinstance(recorded, str) or not recorded:
        raise RoleReviewError(f"{description} path is missing")
    _reject_test10(recorded, description)
    path = Path(recorded)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _verify_binding(
    repo_root: Path, binding: object, description: str
) -> tuple[Path, str]:
    if not isinstance(binding, dict):
        raise RoleReviewError(f"{description} binding is missing")
    path = _resolve(repo_root, binding.get("path"), description)
    expected = binding.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise RoleReviewError(f"{description} binding has no valid sha256")
    if not path.is_file():
        raise RoleReviewError(f"{description} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RoleReviewError(f"{description} checksum mismatch: {path}")
    return path, actual


def _verify_package_outputs(
    package: Path, description: str
) -> tuple[dict, dict[str, Path]]:
    manifest_path = package / "manifest.json"
    manifest = _read_json(manifest_path, f"{description} manifest")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise RoleReviewError(f"{description} manifest has no outputs")
    verified: dict[str, Path] = {}
    for name, expected in outputs.items():
        if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
            raise RoleReviewError(f"{description} has invalid output binding")
        path = package / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RoleReviewError(f"{description} output checksum mismatch: {name}")
        verified[name] = path
    return manifest, verified


def _simultaneous_sample_index(
    samples_path: Path, game: str
) -> dict[tuple[int, tuple[int, int, int, int]], dict]:
    """Index simultaneous materialized samples by (frame_idx, bbox).

    The simultaneous benchmark anonymizes ``source_tracklet_id`` (it is a hash,
    not the Gold ``tracklet_id``), but its ``bbox`` is taken verbatim from the
    Gold observation, so ``(frame_idx, bbox)`` reliably joins a Gold observation
    to its materialized source frame + crop.  This keeps role review
    checksum-bound to already-frozen frames instead of re-decoding video.
    """
    rows = list(load_jsonl(samples_path, f"{game} simultaneous samples"))
    index: dict[tuple[int, tuple[int, int, int, int]], dict] = {}
    for row in rows:
        frame_idx = row.get("frame_idx")
        bbox = row.get("bbox")
        if frame_idx is None or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            key = (int(frame_idx), tuple(int(v) for v in bbox))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        index[key] = row
    return index


def _binding_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _stratum_for(record_report: RoleEvidenceReport, observation_key: str) -> str:
    """Classify an observation into a sampling stratum using advisory cues only.

    Strata drive stratified sampling (SESSION_HANDOFF A1): accepted / outlier /
    transition / number-conflict / large-box / small-box.  Here we only have
    team + detector + geometry evidence, so the stratum is coarse and *never*
    becomes a label.  Missing team is its own stratum so the sample cannot be
    biased toward well-evidenced rows.
    """
    match = next(r for r in record_report.records if r.observation_key == observation_key)
    team = match.evidence.get("team_observed", {})
    bbox = match.evidence.get("bbox_metrics", {})
    height = bbox.get("height", 0.0)
    if bbox.get("status") == "rejected":
        return "rejected_box"
    if team.get("status") == MISSING:
        return "team_missing"
    # Large vs small box around the median-ish 300px threshold used by the
    # strong-number policy (min_box_height=120) plus headroom.
    if isinstance(height, (int, float)) and height < 150:
        return "small_box"
    if isinstance(height, (int, float)) and height > 350:
        return "large_box"
    return "standard"


def stratified_sample(
    records: RoleEvidenceReport,
    per_stratum: int,
    seed: int,
) -> list[str]:
    """Pick observation keys across strata deterministically.

    Ordering inside a stratum is by ``(frame_idx, observation_key)`` so the
    sample is reproducible without randomness leaking identity order.  The
    ``seed`` only shifts the start offset within each stratum's sorted list, so
    different seeds give different-but-still-deterministic samples.
    """
    by_stratum: dict[str, list[str]] = {}
    for record in records.records:
        stratum = _stratum_for(records, record.observation_key)
        by_stratum.setdefault(stratum, []).append(record.observation_key)
    for stratum in by_stratum:
        by_stratum[stratum].sort()
    chosen: list[str] = []
    for stratum in sorted(by_stratum):
        bucket = by_stratum[stratum]
        if not bucket:
            continue
        # Deterministic rotation: seed shifts the start; we then take the first
        # ``per_stratum`` keys.  No randomness leaks identity order.
        offset = seed % len(bucket)
        rotated = bucket[offset:] + bucket[:offset]
        chosen.extend(rotated[:per_stratum])
    # De-duplicate while preserving order (an observation keys one stratum, so
    # this is a safety net rather than a normal path).
    seen: set[str] = set()
    result: list[str] = []
    for key in chosen:
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def public_evidence(record_report: RoleEvidenceReport, observation_key: str) -> dict:
    """Build the de-identified evidence shown to the reviewer.

    Anything that could anchor identity (team value, component id, raw track,
    LR score, frame number, source path) is stripped.  Only role-relevant
    coarse cues remain: detector class presence, box geometry, whether team /
    features are available, and co-occurrence count.
    """
    record = next(r for r in record_report.records if r.observation_key == observation_key)
    bbox = record.evidence.get("bbox_metrics", {})
    return {
        "bbox_height": bbox.get("height", None),
        "bbox_aspect_ratio": bbox.get("aspect_ratio", None),
        "touches_frame_edge": bbox.get("touches_frame_edge", None),
        "detector_class_available": record.evidence.get("detector_class", {}).get("status") != MISSING,
        "team_evidence_available": record.evidence.get("team_observed", {}).get("status") != MISSING,
        "same_frame_player_count": record.evidence.get("same_frame_player_count", {}).get(
            "value", None
        ),
        # NOTE: no game / raw / component / team value / frame / number / path.
        # NOTE: deterministic feature availability is intentionally omitted
        # here.  Features are component-sample granularity with no per-observation
        # join; showing a guessed availability would mislead the reviewer.
        # Component-level aggregation is a later, separately checksum-bound batch.
    }


def build_role_review_package(
    *,
    config_path: Path,
    repo_root: Path,
    output: Path,
    reviewer: str,
    per_stratum: int,
    seed: int,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    reviewer = reviewer.strip()
    if not reviewer:
        raise RoleReviewError("reviewer is required")
    if not TEMPLATE_PATH.is_file():
        raise RoleReviewError(f"review template is missing: {TEMPLATE_PATH}")
    if not isinstance(per_stratum, int) or per_stratum < 1:
        raise RoleReviewError("per_stratum must be a positive integer")

    config = _read_json(config_path, "role review config")
    if config.get("schema_version") != 1:
        raise RoleReviewError("config must be schema_version 1")
    if config.get("competition") != COMPETITION:
        raise RoleReviewError(f"config competition must be {COMPETITION}")
    if config.get("test10_opened") is not False:
        raise RoleReviewError("config must preserve test10_opened=false")
    if config.get("review_tier") != "owner_single_review":
        raise RoleReviewError("review_tier must be owner_single_review")
    if config.get("production_promotion_allowed") is not False:
        raise RoleReviewError("production_promotion_allowed must be false")

    gold_config_path, gold_config_sha = _verify_binding(
        repo_root, config.get("gold_config"), "Gold config"
    )
    gold_config = _read_json(gold_config_path, "Gold config")
    if gold_config.get("test10_opened") is not False:
        raise RoleReviewError("Gold config does not preserve sealed test10")
    gold_entries = {
        str(entry.get("game")): entry for entry in gold_config.get("gold_games", [])
    }

    game_entries = config.get("games")
    if not isinstance(game_entries, list) or not game_entries:
        raise RoleReviewError("config games must be a non-empty array")
    configured_games = {str(entry.get("game")) for entry in game_entries}
    # Reject any sealed test10 reference as early as possible, before any
    # subset/ownership check that could mask the real reason.
    for game in configured_games:
        _reject_test10(game, "role review game")
    if configured_games - set(gold_entries):
        raise RoleReviewError("configured games must be a subset of frozen Gold games")

    template_sha = sha256_file(TEMPLATE_PATH)
    # Create the output directory before the game loop: the loop writes crops
    # into ``output/crops`` as it goes, then we render HTML and write the
    # JSON manifests afterwards.
    output.mkdir(parents=True, exist_ok=False)
    game_bindings: list[dict] = []
    review_items: list[dict] = []
    private_rows: list[dict] = []
    coverage_by_game: dict[str, dict[str, int]] = {}
    stratum_counts: dict[str, dict[str, int]] = {}

    for entry in sorted(game_entries, key=lambda row: str(row.get("game"))):
        game = str(entry.get("game", ""))
        _reject_test10(game, "role review game")
        gold_entry = gold_entries[game]
        gold_package = _resolve(repo_root, gold_entry.get("package"), f"{game} Gold package")
        gold_manifest_path = gold_package / "manifest.json"
        if sha256_file(gold_manifest_path) != gold_entry.get("manifest_sha256"):
            raise RoleReviewError(f"{game} Gold manifest checksum mismatch")
        gold_manifest, gold_outputs = _verify_package_outputs(
            gold_package, f"{game} Gold package"
        )
        if gold_manifest.get("review_tier") != "independent_dual_review":
            raise RoleReviewError(f"{game} component package is not dual-review Gold")
        gold_rows = list(
            load_jsonl(gold_outputs["component_tracklets.jsonl"], f"{game} Gold observations")
        )

        team_binding = entry.get("team_evidence")
        if team_binding is None:
            team_rows = None
        else:
            team_path, team_sha = _verify_binding(
                repo_root, team_binding, f"{game} team evidence"
            )
            team_rows = list(load_jsonl(team_path, f"{game} team evidence"))
        feature_path, feature_sha = _verify_binding(
            repo_root, entry.get("deterministic_features"), f"{game} deterministic features"
        )
        det_features = list(
            load_jsonl(feature_path, f"{game} deterministic features")
        )

        report = build_role_evidence(
            gold_rows=gold_rows,
            team_rows=team_rows,
            det_features=det_features,
            game=game,
        )

        # Materialized source frames: reuse the already-frozen simultaneous
        # benchmark samples rather than re-decoding video.  An observation can
        # only become an annotatable review item if its (frame_idx, bbox) has a
        # materialized source frame; otherwise it is recorded as an honest
        # coverage gap, never silently dropped or guessed.
        sim_manifest_path, sim_manifest_sha = _verify_binding(
            repo_root, entry.get("simultaneous_manifest"), f"{game} simultaneous manifest"
        )
        sim_package = sim_manifest_path.parent
        if sha256_file(sim_manifest_path) != sim_manifest_sha:
            raise RoleReviewError(f"{game} simultaneous manifest drifted during audit")
        sim_manifest, sim_outputs = _verify_package_outputs(
            sim_package, f"{game} simultaneous benchmark"
        )
        if "samples.jsonl" not in sim_outputs:
            raise RoleReviewError(f"{game} simultaneous package has no samples.jsonl")
        sample_index = _simultaneous_sample_index(sim_outputs["samples.jsonl"], game)

        record_by_key = {r.observation_key: r for r in report.records}
        materialized_keys: list[str] = []
        for record in report.records:
            key = (record.frame_idx, record.bbox)
            if key in sample_index:
                materialized_keys.append(record.observation_key)

        coverage_by_game[game] = {
            "observations": len(report.records),
            "materialized_for_crop": len(materialized_keys),
            "team_observed": report.coverage["team_observed"]["observed"],
            "team_missing": report.coverage["team_observed"][MISSING],
        }

        # Stratify over the materializable subset only; observations whose frame
        # was never materialized cannot be shown to the reviewer.
        materializable_report = RoleEvidenceReport(
            records=tuple(r for r in report.records if r.observation_key in set(materialized_keys)),
            coverage=report.coverage,
            input_binding=report.input_binding,
        )
        chosen_keys = stratified_sample(
            materializable_report, per_stratum=per_stratum, seed=seed
        )
        local_strata: dict[str, int] = {}
        for observation_key in chosen_keys:
            record = record_by_key[observation_key]
            stratum = _stratum_for(report, observation_key)
            local_strata[stratum] = local_strata.get(stratum, 0) + 1
            sample = sample_index[(record.frame_idx, record.bbox)]
            source_frame = sim_package / str(sample["frame_path"])
            if not source_frame.is_file():
                raise RoleReviewError(f"{game} materialized frame missing: {source_frame}")
            if sha256_file(source_frame) != sample["frame_sha256"]:
                raise RoleReviewError(f"{game} source frame checksum mismatch: {source_frame}")
            review_id = "role-" + hashlib.sha256(
                f"{game}\x1f{observation_key}\x1f{template_sha}".encode()
            ).hexdigest()[:16]
            crop_relative = Path("crops") / f"{review_id}.jpg"
            crop_row = {
                "frame_idx": record.frame_idx,
                "x1": record.bbox[0],
                "y1": record.bbox[1],
                "x2": record.bbox[2],
                "y2": record.bbox[3],
            }
            write_evidence_crop(
                source_frame, crop_row, output / crop_relative, "subject", 1
            )
            public_evidence_payload = public_evidence(report, observation_key)
            public_evidence_payload["crop_path"] = crop_relative.as_posix()
            review_items.append(
                {
                    "review_id": review_id,
                    "public_evidence": public_evidence_payload,
                    "allowed_labels": list(LABELS),
                }
            )
            private_rows.append(
                {
                    "review_id": review_id,
                    "game": game,
                    "observation_key": observation_key,
                    "frame_idx": record.frame_idx,
                    "source_tracklet_key": record.source_tracklet_key,
                    "stratum": stratum,
                    "bbox": list(record.bbox),
                    "source_frame_path": str(source_frame),
                    "source_frame_sha256": sample["frame_sha256"],
                    "crop_path": crop_relative.as_posix(),
                    "crop_sha256": sha256_file(output / crop_relative),
                }
            )
        stratum_counts[game] = local_strata

        binding_entry: dict[str, str] = {
            "game": game,
            "gold_package": str(gold_package),
            "gold_manifest_sha256": str(gold_entry.get("manifest_sha256")),
            "deterministic_features": str(feature_path),
            "deterministic_features_sha256": feature_sha,
            "simultaneous_manifest": str(sim_manifest_path),
            "simultaneous_manifest_sha256": sim_manifest_sha,
        }
        if team_binding is not None:
            binding_entry["team_evidence"] = str(_resolve(repo_root, team_binding.get("path"), f"{game} team path"))
            binding_entry["team_evidence_sha256"] = team_sha  # type: ignore[name-defined]
        game_bindings.append(binding_entry)

    binding_payload = {
        "competition": COMPETITION,
        "review_tier": "owner_single_review",
        "template_sha256": template_sha,
        "games": game_bindings,
        "per_stratum": per_stratum,
        "seed": seed,
    }
    binding_sha = _binding_sha256(binding_payload)

    # Render the public HTML page (no private fields embedded except review_id).
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "__REVIEW_ITEMS_JSON__": json.dumps(
            review_items, ensure_ascii=False, separators=(",", ":")
        ).replace("</", "<\\/"),
        "__BINDING_JSON__": json.dumps(binding_sha),
        "__NAMESPACE_JSON__": json.dumps(binding_sha[:16]),
    }
    for marker, value in replacements.items():
        if marker not in html:
            raise RoleReviewError(f"review template is missing placeholder {marker}")
        html = html.replace(marker, value)

    review_items_path = output / "review_items.json"
    private_path = output / "private_manifest.jsonl"
    html_path = output / "index.html"
    manifest_path = output / "manifest.json"
    _write_json(review_items_path, review_items)
    _write_jsonl(private_path, private_rows)
    html_path.write_text(html, encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "competition": COMPETITION,
        "purpose": "blind role gold review (dry-run format verification)",
        "advisory_only": True,
        "gold_eligible": False,
        "candidate_only": True,
        "production_change_allowed": False,
        "production_promotion_allowed": False,
        "training_allowed": False,
        "unseen_claim": False,
        "test10_opened": False,
        "review_tier": "owner_single_review",
        "independent_dual_review": False,
        "reviewer": reviewer,
        "per_stratum": per_stratum,
        "seed": seed,
        "review_cases": len(review_items),
        "binding_sha256": binding_sha,
        "template_sha256": template_sha,
        "selection_policy": "stratified sampling across role strata; team/LR/detector class order or evidence only, never a label",
        "coverage": coverage_by_game,
        "strata": stratum_counts,
        "evidence_gaps": {
            "deterministic_features_per_observation": (
                "not joinable per observation; component-sample granularity has no "
                "per-observation key on the Gold row. Component-level aggregation "
                "requires the separately checksum-bound simultaneous-manifest sample "
                "map and is deferred to a later batch."
            ),
            "gmm_outlier": (
                "only test11 has a team-posterior GMM outlier signal; the 7 "
                "development games have no GMM outlier feature, so role reject "
                "cues from colour-model outlier are unavailable in this dry-run."
            ),
            "team_evidence": (
                "test4 has no frozen team evidence row; its observations fall in "
                "the team_missing stratum and stay role-unknown rather than "
                "guessing a team-derived cue."
            ),
            "stratum_coverage": (
                "first-pass strata (small_box / standard / team_missing) do not yet "
                "isolate accepted vs outlier vs transition vs number-conflict rows; "
                "those finer strata require GMM/number evidence that is not yet "
                "materialized for all 7 games."
            ),
            "crop_materialization_scope": (
                "crops reuse the already-frozen simultaneous-benchmark frames, which "
                "are component-sampled on-court frames. Role-hard samples (sideline, "
                "referee, isolated bench figures) are generally NOT in those frames, "
                "so this dry-run is annotatable but biased toward on-court players. "
                "Covering role-hard samples needs a separate video re-decode "
                "materialization (path B), deferred to a later batch."
            ),
        },
        "inputs": {
            "config": {"path": str(config_path.resolve()), "sha256": sha256_file(config_path)},
            "gold_config": {"path": str(gold_config_path), "sha256": gold_config_sha},
            "games": game_bindings,
        },
        "outputs": {
            "review_items.json": sha256_file(review_items_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "index.html": sha256_file(html_path),
        },
    }
    _write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_role_review_package(
        config_path=args.config,
        repo_root=args.repo_root,
        output=args.output,
        reviewer=args.reviewer,
        per_stratum=args.per_stratum,
        seed=args.seed,
    )
    json.dump(manifest, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
