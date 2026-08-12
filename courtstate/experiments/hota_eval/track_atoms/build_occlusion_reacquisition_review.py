"""Build a blind owner review queue for high-value occlusion candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, _verify_file, sha256_file
from build_simple_atom_review import write_evidence_crop


class OcclusionReviewError(ReadinessError):
    """A review package binding or selection is invalid."""


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _output(manifest_path: Path, manifest: dict, name: str) -> Path:
    path = manifest_path.parent / name
    if not path.is_file() or sha256_file(path) != (manifest.get("outputs") or {}).get(name):
        raise OcclusionReviewError(f"output checksum mismatch: {name}")
    return path


def _render(template: str, items: list[dict], binding: str, reviewer: str) -> str:
    return (
        template.replace("__REVIEW_ITEMS_JSON__", json.dumps(items, ensure_ascii=False, separators=(",", ":")))
        .replace("__BINDING_JSON__", json.dumps(binding))
        .replace("__REVIEWER_JSON__", json.dumps(reviewer))
        .replace("__NAMESPACE_JSON__", json.dumps("occlusion-reacquisition-v1"))
        .replace("跨轨球员身份盲审", "遮挡复位身份盲审")
    )


def _select(rows: list[dict], per_game: int) -> list[dict]:
    by_game_event: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("gold_relation") == "unknown_or_outside" and int(row.get("rank", 999)) <= 2:
            by_game_event[row["game"]][row["event_id"]].append(row)
    selected = []
    for game in sorted(by_game_event):
        summaries = []
        for event_id, event_rows in by_game_event[game].items():
            ordered = sorted(event_rows, key=lambda row: int(row["rank"]))
            top = ordered[0]
            all_event = [row for row in rows if row["event_id"] == event_id]
            scores = sorted((float(row["kpr_similarity"]) for row in all_event), reverse=True)
            margin = scores[0] - scores[1] if len(scores) > 1 else float("inf")
            summaries.append((event_id, top, margin))
        high = sorted(summaries, key=lambda item: (-float(item[1]["kpr_similarity"]), item[0]))
        ambiguous = sorted(summaries, key=lambda item: (item[2], item[0]))
        chosen = []
        for pool in (high, ambiguous):
            for item in pool:
                if item[0] not in {row[0] for row in chosen}:
                    chosen.append(item)
                if len(chosen) >= per_game:
                    break
            if len(chosen) >= per_game:
                break
        selected.extend({**row, "selection_margin": margin} for _, row, margin in chosen)
    return sorted(selected, key=lambda row: (row["game"], row["event_id"]))


def build(config_path: Path, repo_root: Path, output: Path) -> dict:
    _reject_test10(config_path, "occlusion review config path")
    config = _read_json(config_path, "occlusion review config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False or config.get("review_tier") != "owner_single_review":
        raise OcclusionReviewError("review config safety contract mismatch")
    if output.exists():
        raise OcclusionReviewError(f"output already exists: {output}")
    evaluation_path, evaluation_sha = _verify_file(repo_root, config.get("evaluation_manifest"), "clean KPR evaluation manifest")
    evaluation = _read_json(evaluation_path, "clean KPR evaluation manifest")
    if evaluation.get("test10_opened") is not False or evaluation.get("production_change_allowed") is not False:
        raise OcclusionReviewError("evaluation safety mismatch")
    ranked_path = _output(evaluation_path, evaluation, "ranked_candidates.jsonl")
    selected = _select(_read_jsonl(ranked_path, "ranked candidates"), int(config.get("events_per_game", 10)))

    request_path, request_sha = _verify_file(repo_root, config.get("request_manifest"), "appearance request manifest")
    request_manifest = _read_json(request_path, "appearance request manifest")
    requests_path = _output(request_path, request_manifest, "appearance_requests.jsonl")
    request_index = {(row["event_id"], int(row["target_tracklet_id"])): row for row in _read_jsonl(requests_path, "appearance requests")}

    frames_path, frames_sha = _verify_file(repo_root, config.get("frames_manifest"), "appearance frames manifest")
    frames_manifest = _read_json(frames_path, "appearance frames manifest")
    if frames_manifest.get("test10_opened") is not False or frames_manifest.get("production_change_allowed") is not False:
        raise OcclusionReviewError("frames manifest safety mismatch")
    sample_indexes = {}
    for game in sorted({row["game"] for row in selected}):
        game_manifest_path = frames_path.parent / game / "manifest.json"
        expected = (frames_manifest.get("outputs") or {}).get(f"{game}/manifest.json")
        if not game_manifest_path.is_file() or sha256_file(game_manifest_path) != expected:
            raise OcclusionReviewError(f"{game} frame manifest mismatch")
        game_manifest = _read_json(game_manifest_path, f"{game} frame manifest")
        samples_path = game_manifest_path.parent / "samples.jsonl"
        if sha256_file(samples_path) != (game_manifest.get("outputs") or {}).get("samples.jsonl"):
            raise OcclusionReviewError(f"{game} frame samples mismatch")
        sample_indexes[game] = {row["sample_id"]: row for row in _read_jsonl(samples_path, f"{game} frame samples")}

    output.mkdir(parents=True)
    review_items, private = [], []
    for order, candidate in enumerate(selected, 1):
        key = candidate["event_id"], int(candidate["target_tracklet_id"])
        request = request_index.get(key)
        if request is None or request.get("request_ready") is not True:
            raise OcclusionReviewError(f"selected candidate lacks ready request: {key}")
        review_id = "occ-" + hashlib.sha256(f"{key[0]}|{key[1]}".encode()).hexdigest()[:16]
        evidence, private_evidence = [], []
        for side, ids in (("left", request["source_sample_ids"]), ("right", request["target_sample_ids"])):
            for index, sample_id in enumerate(ids[:4], 1):
                sample = sample_indexes[candidate["game"]].get(sample_id)
                if sample is None:
                    raise OcclusionReviewError(f"missing frame sample: {sample_id}")
                relative = Path("crops") / review_id / f"{side}_{index:02d}.jpg"
                source = frames_path.parent / candidate["game"] / sample["frame_path"]
                bbox = sample["bbox"]
                write_evidence_crop(source, {"frame_idx": sample["frame_idx"], "x1": bbox[0], "y1": bbox[1], "x2": bbox[2], "y2": bbox[3]}, output / relative, side, index)
                evidence.append({"order": index, "path": relative.as_posix(), "side": side})
                private_evidence.append({"crop_path": relative.as_posix(), "crop_sha256": sha256_file(output / relative), "sample_id": sample_id, "side": side})
        review_items.append({"evidence": evidence, "review_id": review_id, "review_order": order})
        private.append({**candidate, "evidence": private_evidence, "review_id": review_id, "review_order": order})

    input_payload = {
        "evaluation_manifest": {"path": str(evaluation_path), "sha256": evaluation_sha},
        "frames_manifest": {"path": str(frames_path), "sha256": frames_sha},
        "request_manifest": {"path": str(request_path), "sha256": request_sha},
        "selection": "per game: highest top1 similarity then smallest top1/top2 margin; unknown relations only",
    }
    binding = hashlib.sha256(json.dumps(input_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    items_path, private_path, binding_path = output / "review_items.json", output / "private_manifest.jsonl", output / "input_binding.json"
    _write_json(items_path, review_items); _write_jsonl(private_path, private); _write_json(binding_path, input_payload)
    template = Path(__file__).with_name("cross_track_identity_review_template.html").read_text(encoding="utf-8")
    html_path = output / "index.html"
    html_path.write_text(_render(template, review_items, binding, config["reviewer"]), encoding="utf-8")
    manifest = {
        "advisory_only": True, "binding_sha256": binding, "candidate_only": True,
        "gold_eligible": False, "labels": ["same_identity", "different_identity", "uncertain"],
        "outputs": {path.name: sha256_file(path) for path in (binding_path, html_path, private_path, items_path)},
        "production_change_allowed": False, "review_cases": len(review_items),
        "review_tier": "owner_single_review", "reviewer": config["reviewer"],
        "schema_version": 1, "test10_opened": False, "training_allowed": False,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path); parser.add_argument("--repo-root", default=Path.cwd(), type=Path); parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = build(args.config.resolve(), args.repo_root.resolve(), args.output.resolve())
        print(json.dumps({"review_cases": result["review_cases"]}, sort_keys=True)); return 0
    except (OcclusionReviewError, ReadinessError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"occlusion review build failed closed: {error}", file=sys.stderr); return 2


if __name__ == "__main__": sys.exit(main())
