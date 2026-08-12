"""Evaluate conservative occlusion confirmation gates on owner development Gold."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, _verify_file, sha256_file


class ConfirmationGateError(ReadinessError):
    """A confirmation-gate input is invalid."""


def _output(path: Path, manifest: dict, name: str) -> Path:
    result = path.parent / name
    if not result.is_file() or sha256_file(result) != (manifest.get("outputs") or {}).get(name):
        raise ConfirmationGateError(f"output checksum mismatch: {name}")
    return result


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def metrics(rows: list[dict], decisions: dict[tuple[str, int], bool]) -> dict:
    positive = [row for row in rows if row["label"] == "same_identity"]
    negative = [row for row in rows if row["label"] == "different_identity"]
    accepted = lambda row: decisions.get((row["event_id"], row["target_tracklet_id"]), False)
    return {
        "correct_reacquisition": sum(accepted(row) for row in positive),
        "missed_same": sum(not accepted(row) for row in positive),
        "correct_reject_different": sum(not accepted(row) for row in negative),
        "wrong_merge": sum(accepted(row) for row in negative),
    }


def evaluate(config_path: Path, repo_root: Path) -> dict:
    config = _read_json(config_path, "confirmation gate config")
    _reject_test10(config_path, "confirmation gate config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise ConfirmationGateError("config safety mismatch")
    evaluation_scope = config.get("evaluation_scope", "development_post_gold")
    if evaluation_scope not in {"development_post_gold", "label_unseen_frozen_policy_confirmation"}:
        raise ConfirmationGateError("invalid evaluation_scope")
    gold_path, gold_sha = _verify_file(repo_root, config.get("owner_gold_manifest"), "owner Gold manifest")
    gold_manifest = _read_json(gold_path, "owner Gold manifest")
    if gold_manifest.get("review_tier") != "owner_single_review" or gold_manifest.get("production_change_allowed") is not False:
        raise ConfirmationGateError("owner Gold safety mismatch")
    gold_rows = [row for row in _read_jsonl(_output(gold_path, gold_manifest, "reviewed_relations.jsonl"), "owner relations") if row.get("development_evaluation_eligible") is True]

    appearance_path, appearance_sha = _verify_file(repo_root, config.get("appearance_evaluation_manifest"), "appearance manifest")
    appearance_manifest = _read_json(appearance_path, "appearance manifest")
    appearance = _read_jsonl(_output(appearance_path, appearance_manifest, "scored_candidates.jsonl"), "appearance scores")
    motion_path, motion_sha = _verify_file(repo_root, config.get("motion_evaluation_manifest"), "motion manifest")
    motion_manifest = _read_json(motion_path, "motion manifest")
    motion = {(row["event_id"], int(row["target_tracklet_id"])): row for row in _read_jsonl(_output(motion_path, motion_manifest, "scored_candidates.jsonl"), "motion scores")}
    by_event = defaultdict(list)
    for row in appearance:
        if row.get("kpr_similarity") is not None:
            by_event[row["event_id"]].append(row)
    enriched = []
    for gold in gold_rows:
        key = gold["event_id"], int(gold["target_tracklet_id"])
        candidates = sorted(by_event[gold["event_id"]], key=lambda row: (-row["kpr_similarity"], row["target_tracklet_id"]))
        candidate = next((row for row in candidates if int(row["target_tracklet_id"]) == key[1]), None)
        if candidate is None or key not in motion:
            raise ConfirmationGateError(f"Gold relation lacks evidence: {key}")
        rank = candidates.index(candidate) + 1
        margin = candidate["kpr_similarity"] - candidates[1]["kpr_similarity"] if rank == 1 and len(candidates) > 1 else -1.0
        enriched.append({**gold, "kpr_similarity": candidate["kpr_similarity"], "kpr_rank": rank, "top1_margin": margin, "motion_score": motion[key]["immediate_motion_score"], "team_relation": motion[key]["team_relation"]})

    policies = config.get("policies")
    if not isinstance(policies, list) or not policies:
        raise ConfirmationGateError("no policies configured")
    reports = []
    policy_decisions = []
    for policy in policies:
        name = policy["name"]
        decisions = {}
        for row in enriched:
            decisions[(row["event_id"], row["target_tracklet_id"])] = (
                row["kpr_rank"] == 1
                and row["kpr_similarity"] >= float(policy["minimum_kpr_similarity"])
                and row["top1_margin"] >= float(policy["minimum_top1_margin"])
                and row["motion_score"] <= float(policy["maximum_motion_score"])
                and (not policy["reject_opposite_team"] or row["team_relation"] != "opposite")
            )
        reports.append({"name": name, "policy": policy, **metrics(enriched, decisions)})
        policy_decisions.append(decisions)
    if len(policy_decisions) > 1:
        consensus = {
            key: all(decisions.get(key, False) for decisions in policy_decisions)
            for key in policy_decisions[0]
        }
        reports.append({
            "name": "intersection_of_all_development_zero_wrong_merge_policies",
            "policy": {"members": [policy["name"] for policy in policies]},
            **metrics(enriched, consensus),
        })
    return {
        "advisory_only": True,
        "automatic_identity_decisions": 0,
        "bindings": {"appearance": {"path": str(appearance_path), "sha256": appearance_sha}, "motion": {"path": str(motion_path), "sha256": motion_sha}, "owner_gold": {"path": str(gold_path), "sha256": gold_sha}},
        "gold_counts": {"same_identity": sum(row["label"] == "same_identity" for row in enriched), "different_identity": sum(row["label"] == "different_identity" for row in enriched)},
        "policies": reports,
        "production_change_allowed": False,
        "schema_version": 1,
        "test10_opened": False,
        "training_allowed": False,
        "evaluation_scope": evaluation_scope,
        "unseen_claim": evaluation_scope == "label_unseen_frozen_policy_confirmation",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", required=True, type=Path); parser.add_argument("--repo-root", default=Path.cwd(), type=Path); parser.add_argument("--output", required=True, type=Path); args = parser.parse_args(argv)
    try:
        if args.output.exists(): raise ConfirmationGateError(f"output already exists: {args.output}")
        result = evaluate(args.config.resolve(), args.repo_root.resolve()); args.output.mkdir(parents=True); report=args.output/"evaluation.json"; _write(report,result); _write(args.output/"manifest.json", {"advisory_only":True,"inputs":result["bindings"],"outputs":{"evaluation.json":sha256_file(report)},"production_change_allowed":False,"schema_version":1,"test10_opened":False,"training_allowed":False}); print(json.dumps(result["policies"],ensure_ascii=False,sort_keys=True)); return 0
    except (ConfirmationGateError,ReadinessError,OSError,ValueError,KeyError,TypeError) as error:
        print(f"confirmation gate evaluation failed closed: {error}",file=sys.stderr); return 2


if __name__ == "__main__": sys.exit(main())
