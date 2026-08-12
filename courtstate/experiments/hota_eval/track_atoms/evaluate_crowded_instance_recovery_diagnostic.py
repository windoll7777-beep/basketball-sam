"""Fuse detector, pose and temporal-repeat signals for crowded-instance diagnostics."""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_json, _read_jsonl, _reject_test10, _verify_file, sha256_file


class CrowdedDiagnosticError(ReadinessError):
    """A crowded-instance diagnostic input is incomplete or unsafe."""


def _iou(left: list[float], right: list[float]) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _nms(rows: list[dict], threshold: float) -> list[dict]:
    kept = []
    for row in sorted(rows, key=lambda item: (-float(item["score"]), item["bbox"])):
        if all(_iou(row["bbox"], other["bbox"]) < threshold for other in kept):
            kept.append(row)
    return kept


def _matched_instances(rf_rows: list[dict], pose_rows: list[dict], minimum_iou: float) -> int:
    edges = sorted(
        (
            (_iou(rf["bbox"], pose["box"]), rf_index, pose_index)
            for rf_index, rf in enumerate(rf_rows)
            for pose_index, pose in enumerate(pose_rows)
            if _iou(rf["bbox"], pose["box"]) >= minimum_iou
        ),
        reverse=True,
    )
    used_rf: set[int] = set()
    used_pose: set[int] = set()
    for _, rf_index, pose_index in edges:
        if rf_index not in used_rf and pose_index not in used_pose:
            used_rf.add(rf_index)
            used_pose.add(pose_index)
    return len(used_rf)


def evaluate(config_path: Path, repo_root: Path) -> tuple[list[dict], list[dict], dict]:
    _reject_test10(config_path, "crowded diagnostic config")
    config = _read_json(config_path, "crowded diagnostic config")
    if config.get("schema_version") != 1 or config.get("test10_opened") is not False:
        raise CrowdedDiagnosticError("config safety mismatch")
    parameters = config.get("parameters") or {}
    rf_confidence = float(parameters.get("rf_confidence", 0.3))
    nms_iou = float(parameters.get("nms_iou", 0.7))
    minimum_pose_keypoints = int(parameters.get("minimum_pose_keypoints", 4))
    minimum_match_iou = float(parameters.get("minimum_match_iou", 0.25))
    minimum_repeat = int(parameters.get("minimum_repeat_per_side", 2))
    minimum_track_observations = int(parameters.get("minimum_track_observations", 3))
    minimum_track_span_heights = float(parameters.get("minimum_track_span_heights", 0.2))
    if not (0 < rf_confidence < 1 and 0 < nms_iou <= 1 and minimum_pose_keypoints > 0 and 0 < minimum_match_iou <= 1 and minimum_repeat >= 2 and minimum_track_observations >= 2 and minimum_track_span_heights >= 0):
        raise CrowdedDiagnosticError("invalid diagnostic parameters")

    package_path, package_sha = _verify_file(repo_root, config.get("owner_review_manifest"), "owner review manifest")
    package = _read_json(package_path, "owner review manifest")
    if package.get("test10_opened") is not False or package.get("review_tier") != "owner_single_review":
        raise CrowdedDiagnosticError("owner review safety mismatch")
    private_path = package_path.parent / "private_manifest.jsonl"
    if sha256_file(private_path) != (package.get("outputs") or {}).get("private_manifest.jsonl"):
        raise CrowdedDiagnosticError("owner private manifest checksum mismatch")
    private = {row["review_id"]: row for row in _read_jsonl(private_path, "owner private manifest")}
    answers_path = package_path.parent / "feishu_owner_answers.json"
    answers = _read_json(answers_path, "owner answers")
    if answers.get("binding_sha256") != package.get("binding_sha256") or set(answers.get("answers") or {}) != set(private):
        raise CrowdedDiagnosticError("owner answers binding or coverage mismatch")

    diagnostic_path, diagnostic_sha = _verify_file(repo_root, config.get("diagnostic_manifest"), "diagnostic input manifest")
    diagnostic = _read_json(diagnostic_path, "diagnostic input manifest")
    if diagnostic.get("test10_opened") is not False or diagnostic.get("production_change_allowed") is not False:
        raise CrowdedDiagnosticError("diagnostic input safety mismatch")

    def output_rows(name: str) -> dict[str, dict]:
        path = diagnostic_path.parent / name
        if sha256_file(path) != (diagnostic.get("outputs") or {}).get(name):
            raise CrowdedDiagnosticError(f"diagnostic output checksum mismatch: {name}")
        rows = _read_jsonl(path, name)
        result = {row["sample_id"]: row for row in rows}
        if len(result) != len(rows):
            raise CrowdedDiagnosticError(f"duplicate sample_id: {name}")
        return result

    pose = output_rows("pose_candidates.jsonl")
    rf = output_rows("rf_roi_candidates.jsonl")
    if set(pose) != set(rf):
        raise CrowdedDiagnosticError("pose and RF sample scope mismatch")

    candidate_path, candidate_sha = _verify_file(repo_root, config.get("candidate_manifest"), "occlusion candidate manifest")
    candidate_manifest = _read_json(candidate_path, "occlusion candidate manifest")
    if candidate_manifest.get("test10_opened") is not False or candidate_manifest.get("production_change_allowed") is not False:
        raise CrowdedDiagnosticError("candidate manifest safety mismatch")
    track_bindings = (candidate_manifest.get("inputs") or {}).get("tracklets")
    if not isinstance(track_bindings, dict):
        raise CrowdedDiagnosticError("candidate manifest lacks tracklets")
    tracks: dict[tuple[str, int, int], list[dict]] = collections.defaultdict(list)
    for game, binding in track_bindings.items():
        track_path, _ = _verify_file(repo_root, binding, f"{game} candidate tracklets")
        for row in _read_jsonl(track_path, f"{game} candidate tracklets"):
            tracks[(game, int(row.get("shot_id", 0)), int(row.get("tracklet_id", row.get("obj_id"))))].append(row)
    event_path = candidate_path.parent / "occlusion_events.jsonl"
    if sha256_file(event_path) != (candidate_manifest.get("outputs") or {}).get("occlusion_events.jsonl"):
        raise CrowdedDiagnosticError("occlusion events checksum mismatch")
    events = {row["event_id"]: row for row in _read_jsonl(event_path, "occlusion events")}

    def track_motion(game: str, shot: int, track_id: int) -> dict:
        rows = tracks.get((game, shot, track_id), [])
        if not rows:
            raise CrowdedDiagnosticError(f"missing source track: {(game, shot, track_id)}")
        heights = [float(row["y2"]) - float(row["y1"]) for row in rows]
        median_height = statistics.median(heights)
        centers = [((float(row["x1"]) + float(row["x2"])) / 2, (float(row["y1"]) + float(row["y2"])) / 2) for row in rows]
        span = math.hypot(max(x for x, _ in centers) - min(x for x, _ in centers), max(y for _, y in centers) - min(y for _, y in centers))
        normalized_span = span / median_height if median_height > 0 else 0.0
        return {"observation_count": len(rows), "span_heights": normalized_span, "temporal_motion_supported": len(rows) >= minimum_track_observations and normalized_span >= minimum_track_span_heights}

    sample_rows = []
    sample_result = {}
    uncertain_ids = sorted(review_id for review_id, answer in answers["answers"].items() if answer.get("label") == "uncertain")
    for review_id in uncertain_ids:
        for evidence in private[review_id]["evidence"]:
            sample_id = evidence["sample_id"]
            if sample_id not in pose:
                raise CrowdedDiagnosticError(f"owner evidence lacks diagnostic sample: {sample_id}")
            rf_candidates = _nms(
                [row for row in rf[sample_id]["raw_detections"] if row.get("class") == "player" and float(row["score"]) >= rf_confidence],
                nms_iou,
            )
            pose_candidates = [row for row in pose[sample_id]["pose_detections"] if int(row["visible_keypoints"]) >= minimum_pose_keypoints]
            matched = _matched_instances(rf_candidates, pose_candidates, minimum_match_iou)
            row = {
                "evidence_side": evidence["side"],
                "matched_rf_pose_instances": matched,
                "multi_instance_proposal": matched >= 2,
                "review_id": review_id,
                "sample_id": sample_id,
            }
            sample_rows.append(row)
            sample_result[(review_id, sample_id)] = row

    event_rows = []
    for review_id in uncertain_ids:
        repeated_by_side = {}
        for side in ("left", "right"):
            samples = [row for row in sample_rows if row["review_id"] == review_id and row["evidence_side"] == side]
            repeated_by_side[side] = sum(row["multi_instance_proposal"] for row in samples)
        repeated = any(count >= minimum_repeat for count in repeated_by_side.values())
        private_row = private[review_id]
        event = events.get(private_row["event_id"])
        if event is None:
            raise CrowdedDiagnosticError(f"missing occlusion event: {private_row['event_id']}")
        game, shot = private_row["game"], int(event["shot_id"])
        motion_by_side = {
            "left": track_motion(game, shot, int(event["source_tracklet_id"])),
            "right": track_motion(game, shot, int(private_row["target_tracklet_id"])),
        }
        high_priority = any(
            repeated_by_side[side] >= minimum_repeat and motion_by_side[side]["temporal_motion_supported"]
            for side in ("left", "right")
        )
        event_rows.append({
            "automatic_split_allowed": False,
            "diagnostic_class": "high_priority_temporal_multi_instance" if high_priority else "repeated_rf_pose_multi_instance" if repeated else "insufficient_repeated_multi_instance_evidence",
            "identity_decision": "pending",
            "motion_by_side": motion_by_side,
            "repeat_count_by_side": repeated_by_side,
            "review_id": review_id,
        })
    counts = collections.Counter(row["diagnostic_class"] for row in event_rows)
    report = {
        "advisory_only": True,
        "bindings": {
            "diagnostic_manifest": {"path": str(diagnostic_path), "sha256": diagnostic_sha},
            "candidate_manifest": {"path": str(candidate_path), "sha256": candidate_sha},
            "owner_answers": {"path": str(answers_path), "sha256": sha256_file(answers_path)},
            "owner_review_manifest": {"path": str(package_path), "sha256": package_sha},
        },
        "events": len(event_rows),
        "label_informed_selection": True,
        "production_change_allowed": False,
        "summary": dict(sorted(counts.items())),
        "test10_opened": False,
        "training_allowed": False,
    }
    return sample_rows, event_rows, report


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo-root", default=Path.cwd(), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise CrowdedDiagnosticError(f"output already exists: {args.output}")
        samples, events, report = evaluate(args.config.resolve(), args.repo_root.resolve())
        args.output.mkdir(parents=True)
        samples_path = args.output / "sample_diagnostics.jsonl"
        events_path = args.output / "event_diagnostics.jsonl"
        report_path = args.output / "report.json"
        _write_jsonl(samples_path, samples)
        _write_jsonl(events_path, events)
        _write_json(report_path, report)
        _write_json(args.output / "manifest.json", {
            "advisory_only": True,
            "inputs": report["bindings"],
            "outputs": {path.name: sha256_file(path) for path in (events_path, report_path, samples_path)},
            "production_change_allowed": False,
            "schema_version": 1,
            "test10_opened": False,
            "training_allowed": False,
        })
        print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    except (CrowdedDiagnosticError, ReadinessError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"crowded diagnostic failed closed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
