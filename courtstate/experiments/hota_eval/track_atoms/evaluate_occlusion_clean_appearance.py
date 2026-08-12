"""Evaluate clean KPR reacquisition ranking without making identity decisions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, _verify_file, sha256_file
from evaluate_boundary_endpoint_kpr import aggregate_side, index_unique, side_similarity


class CleanAppearanceEvaluationError(ReadinessError):
    """A clean appearance evaluation binding is invalid."""


def _manifest_output(manifest_path: Path, manifest: dict, name: str) -> Path:
    path = manifest_path.parent / name
    if not path.is_file() or sha256_file(path) != (manifest.get("outputs") or {}).get(name):
        raise CleanAppearanceEvaluationError(f"output checksum mismatch: {name}")
    return path


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _ranking_metrics(ranked: dict[str, list[dict]]) -> dict:
    eligible = [rows for rows in ranked.values() if any(row["gold_relation"] == "same_identity" for row in rows)]
    top1 = [rows[0]["gold_relation"] for rows in eligible if rows]
    return {
        "eligible_events_with_same_candidate": len(eligible),
        "top1_same": sum(value == "same_identity" for value in top1),
        "top1_reviewed_different": sum(value == "different_identity" for value in top1),
        "top1_unknown": sum(value == "unknown_or_outside" for value in top1),
        "top2_contains_same": sum(any(row["gold_relation"] == "same_identity" for row in rows[:2]) for rows in eligible),
    }


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "maximum": None, "median": None, "minimum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "maximum": round(float(array.max()), 6),
        "median": round(float(np.median(array)), 6),
        "minimum": round(float(array.min()), 6),
    }


def _pair_auc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return round(wins / (len(positives) * len(negatives)), 6)


def evaluate(config_path: Path, repo_root: Path) -> dict:
    _reject_test10(config_path, "clean appearance evaluation config")
    config = _read_json(config_path, "clean appearance evaluation config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise CleanAppearanceEvaluationError("config must be schema v1 with test10_opened=false")
    request_manifest_path, request_sha = _verify_file(repo_root, config.get("request_manifest"), "request manifest")
    request_manifest = _read_json(request_manifest_path, "request manifest")
    if request_manifest.get("test10_opened") is not False or request_manifest.get("production_change_allowed") is not False:
        raise CleanAppearanceEvaluationError("request manifest safety mismatch")
    requests_path = _manifest_output(request_manifest_path, request_manifest, "appearance_requests.jsonl")
    requests = _read_jsonl(requests_path, "appearance requests")

    baseline_manifest_path, baseline_sha = _verify_file(repo_root, config.get("baseline_evaluation_manifest"), "baseline evaluation manifest")
    baseline_manifest = _read_json(baseline_manifest_path, "baseline evaluation manifest")
    if baseline_manifest.get("test10_opened") is not False or baseline_manifest.get("production_change_allowed") is not False:
        raise CleanAppearanceEvaluationError("baseline evaluation safety mismatch")
    scored_path = _manifest_output(baseline_manifest_path, baseline_manifest, "scored_candidates.jsonl")
    gold = {(row["event_id"], int(row["target_tracklet_id"])): row["gold_relation"] for row in _read_jsonl(scored_path, "baseline scored candidates")}

    embeddings = {}
    embedding_bindings = {}
    for binding in config.get("kpr_manifests", []):
        game = binding.get("game") if isinstance(binding, dict) else None
        if not isinstance(game, str) or game in embedding_bindings:
            raise CleanAppearanceEvaluationError("invalid KPR game binding")
        _reject_test10(game, "clean appearance KPR game")
        manifest_path, digest = _verify_file(repo_root, binding.get("manifest"), f"{game} KPR manifest")
        manifest = _read_json(manifest_path, f"{game} KPR manifest")
        if manifest.get("advisory_only") is not True or manifest.get("training_allowed") is not False:
            raise CleanAppearanceEvaluationError(f"{game} KPR safety mismatch")
        output = manifest.get("output") or {}
        path = Path(str(output.get("path", "")))
        if not path.is_file():
            path = manifest_path.parent / "kpr.jsonl"
        if not path.is_file() or sha256_file(path) != output.get("sha256"):
            raise CleanAppearanceEvaluationError(f"{game} KPR output checksum mismatch")
        for row in _read_jsonl(path, f"{game} KPR embeddings"):
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or sample_id in embeddings:
                raise CleanAppearanceEvaluationError("duplicate or invalid KPR sample")
            embeddings[sample_id] = row
        embedding_bindings[game] = {"manifest": {"path": str(manifest_path), "sha256": digest}, "output": {"path": str(path), "sha256": output["sha256"]}}

    scored = []
    by_event = {}
    unavailable = 0
    for request in requests:
        key = (request["event_id"], int(request["target_tracklet_id"]))
        if key not in gold:
            raise CleanAppearanceEvaluationError(f"request missing baseline Gold relation: {key}")
        similarity = None
        if request.get("request_ready") is True:
            source = aggregate_side(request["source_sample_ids"], embeddings)
            target = aggregate_side(request["target_sample_ids"], embeddings)
            similarity = side_similarity(source, target)
        if similarity is None:
            unavailable += 1
        row = {
            "event_id": key[0], "game": request["game"], "gold_relation": gold[key],
            "identity_decision": "pending", "kpr_similarity": similarity,
            "target_tracklet_id": key[1],
        }
        scored.append(row)
        if similarity is not None:
            by_event.setdefault(key[0], []).append(row)
    ranked = {event_id: sorted(rows, key=lambda row: (-row["kpr_similarity"], row["target_tracklet_id"])) for event_id, rows in by_event.items()}
    metrics = _ranking_metrics(ranked)
    relation_scores = {
        relation: [
            row["kpr_similarity"]
            for row in scored
            if row["gold_relation"] == relation and row["kpr_similarity"] is not None
        ]
        for relation in ("same_identity", "different_identity", "unknown_or_outside")
    }
    ranked_rows = [
        {**row, "rank": rank}
        for event_id in sorted(ranked)
        for rank, row in enumerate(ranked[event_id], 1)
    ]
    return {
        "advisory_only": True,
        "automatic_identity_decisions": 0,
        "bindings": {
            "baseline_evaluation_manifest": {"path": str(baseline_manifest_path), "sha256": baseline_sha},
            "kpr": embedding_bindings,
            "request_manifest": {"path": str(request_manifest_path), "sha256": request_sha},
        },
        "candidate_universe_complete": len(scored) == len(gold),
        "metrics": {
            **metrics,
            "available_candidates": len(scored) - unavailable,
            "pair_auc_same_over_reviewed_different": _pair_auc(
                relation_scores["same_identity"], relation_scores["different_identity"]
            ),
            "relation_distributions": {
                relation: _distribution(values)
                for relation, values in relation_scores.items()
            },
            "total_candidates": len(scored),
            "unavailable_candidates": unavailable,
        },
        "missing_appearance_is_negative_evidence": False,
        "production_change_allowed": False,
        "ranked": ranked_rows,
        "schema_version": 1,
        "scored": scored,
        "test10_opened": False,
        "training_allowed": False,
        "unseen_claim": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo-root", default=Path.cwd(), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise CleanAppearanceEvaluationError(f"output already exists: {args.output}")
        result = evaluate(args.config.resolve(), args.repo_root.resolve())
        args.output.mkdir(parents=True)
        report_path = args.output / "evaluation.json"
        scored_path = args.output / "scored_candidates.jsonl"
        ranked_path = args.output / "ranked_candidates.jsonl"
        _write_json(report_path, {key: value for key, value in result.items() if key not in {"ranked", "scored"}})
        _write_jsonl(scored_path, result["scored"])
        _write_jsonl(ranked_path, result["ranked"])
        _write_json(args.output / "manifest.json", {
            "advisory_only": True, "inputs": result["bindings"],
            "outputs": {path.name: sha256_file(path) for path in (report_path, scored_path, ranked_path)},
            "production_change_allowed": False, "schema_version": 1,
            "test10_opened": False, "training_allowed": False,
        })
        print(json.dumps(result["metrics"], ensure_ascii=False, sort_keys=True))
        return 0
    except (CleanAppearanceEvaluationError, ReadinessError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"clean appearance evaluation failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
