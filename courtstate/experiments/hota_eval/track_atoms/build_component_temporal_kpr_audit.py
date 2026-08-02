"""Build a label-separated temporal KPR audit from reviewed components.

The GPU-facing sample ledger contains only observations.  Human relations,
component membership, eligibility, and exclusion reasons stay in the private
case ledger and are joined back only after embeddings return to the local host.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from bisect_impure_track_atoms import load_json
from build_boundary_endpoint_audit import (
    clipped_box,
    numeric_tracklet_id,
    safe_sample_id,
    write_jsonl,
)
from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import resolve_frame, sha256_file

LINEAGE_MODE = "track_atom_lineage_boundary_followup"
TERMINAL_MODE = "impure_track_adjacent_boundary_localization"
RELATION_LABELS = {"same_identity", "different_identity", "uncertain"}


def _bound_file(meta: object, description: str) -> Path:
    if not isinstance(meta, dict):
        raise ValueError(f"missing bound {description}")
    path = Path(str(meta.get("path", "")))
    if not path.is_file() or sha256_file(path) != meta.get("sha256"):
        raise ValueError(f"bound {description} checksum mismatch")
    return path


def _anchors(row: dict) -> tuple[int, int]:
    left = row.get("left_stable_frame", row.get("left_anchor", row.get("left_frame")))
    right = row.get(
        "right_stable_frame", row.get("right_anchor", row.get("right_frame"))
    )
    if not isinstance(left, int) or not isinstance(right, int) or right <= left:
        raise ValueError("review relation has invalid anchors")
    return left, right


def _relation_key(row: dict) -> tuple[str, int, int]:
    left, right = _anchors(row)
    return str(row.get("tracklet_key", "")), left, right


def _validate_safety(payload: dict, description: str, mode: str) -> None:
    required = {
        "advisory_only": True,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
    }
    if any(payload.get(key) is not value for key, value in required.items()):
        raise ValueError(f"{description} has unsafe review flags")
    if payload.get("localization_method") != mode:
        raise ValueError(f"{description} has the wrong review mode")


GOLD_REVIEW_TIER = "independent_dual_review"


def _validate_component_result(
    component_result: Path,
    require_review_tier: str | None = None,
) -> tuple[dict, list[dict]]:
    if require_review_tier is not None and require_review_tier != GOLD_REVIEW_TIER:
        raise ValueError(f"unsupported review tier: {require_review_tier}")
    gold = require_review_tier is not None
    manifest_path = component_result / "manifest.json"
    report_path = component_result / "identity_components.json"
    rows_path = component_result / "component_tracklets.jsonl"
    manifest = load_json(manifest_path)
    report = load_json(report_path)
    rows = load_rows(rows_path)
    outputs = manifest.get("outputs")
    if gold:
        required_flags = {
            "advisory_only": True,
            "provisional_single_review": False,
            "training_allowed": False,
        }
        if any(
            manifest.get(key) is not value for key, value in required_flags.items()
        ):
            raise ValueError("component manifest has unsafe flags")
        if manifest.get("review_tier") != require_review_tier:
            raise ValueError("component manifest review tier mismatch")
        if (
            manifest.get("identity_eligible") is True
            or manifest.get("gold_eligible") is False
        ):
            raise ValueError("component manifest has unsafe flags")
    else:
        required_flags = {
            "advisory_only": True,
            "provisional_single_review": True,
            "identity_eligible": False,
            "training_allowed": False,
        }
        if any(
            manifest.get(key) is not value for key, value in required_flags.items()
        ):
            raise ValueError("component manifest has unsafe flags")
    if (
        not isinstance(outputs, dict)
        or outputs.get("identity_components.json") != sha256_file(report_path)
        or outputs.get("component_tracklets.jsonl") != sha256_file(rows_path)
    ):
        raise ValueError("component manifest output checksum mismatch")
    if gold:
        report_flags = {
            **required_flags,
            "gold_eligible": True,
            "identity_eligible": False,
            "production_change_allowed": False,
        }
        if any(report.get(key) is not value for key, value in report_flags.items()):
            raise ValueError("component report has unsafe flags")
        if report.get("review_tier") != require_review_tier:
            raise ValueError("component report review tier mismatch")
    else:
        report_flags = {
            **required_flags,
            "gold_eligible": False,
            "production_change_allowed": False,
        }
        if any(report.get(key) is not value for key, value in report_flags.items()):
            raise ValueError("component report has unsafe flags")
    if report.get("summary") != manifest.get("summary"):
        raise ValueError("component report/manifest summary mismatch")

    components = report.get("components")
    if not isinstance(components, list):
        raise ValueError("component report has no component array")
    component_by_id = {}
    for component in components:
        component_id = component.get("identity_component_id")
        if not isinstance(component_id, str) or not component_id:
            raise ValueError("component lacks identity_component_id")
        if component_id in component_by_id:
            raise ValueError(f"duplicate component: {component_id}")
        if gold:
            if (
                component.get("identity_eligible") is not False
                or component.get("training_allowed") is not False
                or component.get("provisional_single_review") is not False
                or component.get("gold_eligible") is not True
                or component.get("review_tier") != require_review_tier
            ):
                raise ValueError(f"component has unsafe flags: {component_id}")
        elif (
            component.get("identity_eligible") is not False
            or component.get("training_allowed") is not False
            or component.get("provisional_single_review") is not True
        ):
            raise ValueError(f"component has unsafe flags: {component_id}")
        component_by_id[component_id] = component

    frames_by_component: dict[str, list[int]] = defaultdict(list)
    roots_by_component: dict[str, set[str]] = defaultdict(set)
    tracklet_keys_by_component: dict[str, set[str]] = defaultdict(set)
    seen_tokens = set()
    assigned = 0
    unknown = 0
    for row in rows:
        root_key = str(row.get("source_root_track_atom_id", ""))
        frame_idx = row.get("frame_idx")
        if not root_key or not isinstance(frame_idx, int):
            raise ValueError("component observation lacks root/frame")
        token = (root_key, frame_idx)
        if token in seen_tokens:
            raise ValueError(f"duplicate component observation: {token}")
        seen_tokens.add(token)
        if (
            row.get("identity_eligible") is not False
            or row.get("training_allowed") is not False
        ):
            raise ValueError(f"component observation has unsafe flags: {token}")
        component_id = row.get("identity_component_id")
        if component_id is None:
            if (
                row.get("tracklet_key") is not None
                or row.get("track_atom_id") is not None
                or row.get("identity_assignment_status") != "unknown_transition"
            ):
                raise ValueError(f"unknown observation has an active identity: {token}")
            unknown += 1
            continue
        if component_id not in component_by_id:
            raise ValueError(f"observation references missing component: {component_id}")
        if row.get("tracklet_key") != component_id:
            raise ValueError(f"assigned observation has inconsistent component: {token}")
        if gold and row.get("review_tier", require_review_tier) != require_review_tier:
            raise ValueError(f"component observation review tier mismatch: {token}")
        frames_by_component[component_id].append(frame_idx)
        roots_by_component[component_id].add(root_key)
        tracklet_keys_by_component[component_id].add(
            str(row.get("source_tracklet_key", ""))
        )
        assigned += 1

    for component_id, component in component_by_id.items():
        frames = sorted(frames_by_component.get(component_id, []))
        if frames != component.get("frame_indices"):
            raise ValueError(f"component frame coverage mismatch: {component_id}")
        if gold:
            source_tracklet_keys = component.get("source_tracklet_keys")
            if (
                not isinstance(source_tracklet_keys, list)
                or not all(isinstance(key, str) and key for key in source_tracklet_keys)
                or set(source_tracklet_keys)
                != tracklet_keys_by_component[component_id] - {""}
            ):
                raise ValueError(
                    f"component source tracklet coverage mismatch: {component_id}"
                )
        elif roots_by_component[component_id] != {component.get("root_track_atom_id")}:
            raise ValueError(f"component root coverage mismatch: {component_id}")
        if len(frames) != component.get("observation_count"):
            raise ValueError(f"component observation count mismatch: {component_id}")
    summary = report.get("summary", {})
    components_key = (
        "gold_identity_components" if gold else "provisional_identity_components"
    )
    if (
        summary.get(components_key) != len(components)
        or summary.get("assigned_observations") != assigned
        or summary.get("unknown_observations") != unknown
        or summary.get("total_observations") != len(rows)
        or summary.get("dropped_observations") != 0
        or assigned + unknown != len(rows)
    ):
        raise ValueError("component summary does not match observations")
    return report, rows


def _lineage_relations(report: dict) -> list[dict]:
    inputs = report.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("component report has no inputs")
    selection_path = _bound_file(inputs.get("selection"), "lineage selection")
    audit_path = _bound_file(inputs.get("lineage_audit"), "lineage audit")
    selection = load_json(selection_path)
    audit = load_json(audit_path)
    _validate_safety(audit, "lineage audit", LINEAGE_MODE)
    events = selection.get("events")
    cases = audit.get("cases")
    if not isinstance(events, list) or not isinstance(cases, list):
        raise ValueError("lineage selection/audit lacks relation arrays")
    event_by_key = {}
    for event in events:
        key = _relation_key(event)
        if key in event_by_key:
            raise ValueError(f"duplicate lineage relation: {key}")
        event_by_key[key] = event
    relations = []
    seen_case_keys = set()
    for case in cases:
        key = _relation_key(case)
        event = event_by_key.get(key)
        label = case.get("label")
        if key in seen_case_keys:
            raise ValueError(f"duplicate lineage audit relation: {key}")
        seen_case_keys.add(key)
        if event is None or label not in RELATION_LABELS:
            raise ValueError(f"invalid lineage audit case: {key}")
        if case.get("source_detector") != "human_followup":
            raise ValueError(f"lineage case has wrong source detector: {key}")
        left, right = _anchors(case)
        relations.append(
            {
                "source": "lineage_followup",
                "review_id": str(case.get("review_id", "")),
                "root_track_atom_id": key[0],
                "left_leaf_track_atom_id": event.get("left_leaf_track_atom_id"),
                "right_leaf_track_atom_id": event.get("right_leaf_track_atom_id"),
                "left_anchor": left,
                "right_anchor": right,
                "label": label,
            }
        )
    if seen_case_keys != set(event_by_key):
        raise ValueError("lineage audit does not cover the complete selection")
    return relations


def _terminal_relations(report: dict) -> list[dict]:
    metas = report.get("inputs", {}).get("terminal_adjacent_audits")
    if not isinstance(metas, list):
        raise ValueError("component report has no terminal audit list")
    relations = []
    seen_review_ids = set()
    seen_relation_keys = set()
    for index, meta in enumerate(metas, 1):
        path = _bound_file(meta, f"terminal audit {index}")
        audit = load_json(path)
        _validate_safety(audit, f"terminal audit {index}", TERMINAL_MODE)
        cases = audit.get("cases")
        if not isinstance(cases, list):
            raise ValueError(f"terminal audit {index} has no cases")
        for case in cases:
            review_id = str(case.get("review_id", ""))
            label = case.get("label")
            if not review_id or review_id in seen_review_ids or label not in RELATION_LABELS:
                raise ValueError(f"invalid terminal review case: {review_id}")
            if case.get("source_detector") != "exhaustive_adjacent":
                raise ValueError(f"terminal case has wrong source detector: {review_id}")
            relation_key = (str(case.get("tracklet_key", "")), *_anchors(case))
            if relation_key in seen_relation_keys:
                raise ValueError(f"duplicate terminal relation: {relation_key}")
            seen_review_ids.add(review_id)
            seen_relation_keys.add(relation_key)
            left, right = _anchors(case)
            relations.append(
                {
                    "source": f"terminal_adjacent_{index}",
                    "review_id": review_id,
                    "leaf_track_atom_id": str(case.get("tracklet_key", "")),
                    "left_anchor": left,
                    "right_anchor": right,
                    "label": label,
                }
            )
    return relations


def _sample_rows(
    component_rows: list[dict], anchor: int, side: str, samples_per_side: int, span: int
) -> list[dict]:
    if side == "left":
        eligible = [
            row for row in component_rows if 0 <= anchor - int(row["frame_idx"]) <= span
        ]
        return sorted(eligible, key=lambda row: int(row["frame_idx"]), reverse=True)[
            :samples_per_side
        ][::-1]
    eligible = [
        row for row in component_rows if 0 <= int(row["frame_idx"]) - anchor <= span
    ]
    return sorted(eligible, key=lambda row: int(row["frame_idx"]))[:samples_per_side]


def build_rows(
    report: dict,
    rows: list[dict],
    frames_dir: Path,
    samples_per_side: int,
    max_frame_span: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    if samples_per_side < 1 or max_frame_span < 0:
        raise ValueError("samples-per-side must be positive and max-frame-span non-negative")
    by_root_frame = {}
    by_leaf_frame = {}
    by_component: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        root_key = str(row["source_root_track_atom_id"])
        leaf_key = str(row["source_leaf_track_atom_id"])
        frame_idx = int(row["frame_idx"])
        by_root_frame[(root_key, frame_idx)] = row
        by_leaf_frame[(leaf_key, frame_idx)] = row
        component_id = row.get("identity_component_id")
        if isinstance(component_id, str):
            by_component[component_id].append(row)
    for component_rows in by_component.values():
        component_rows.sort(key=lambda row: int(row["frame_idx"]))

    relations = _lineage_relations(report) + _terminal_relations(report)
    samples_by_id: dict[str, dict] = {}
    frames_by_index: dict[int, dict] = {}
    private_cases = []
    for index, relation in enumerate(relations, 1):
        left_anchor = int(relation["left_anchor"])
        right_anchor = int(relation["right_anchor"])
        if relation["source"] == "lineage_followup":
            root_key = str(relation["root_track_atom_id"])
            left_row = by_root_frame.get((root_key, left_anchor))
            right_row = by_root_frame.get((root_key, right_anchor))
        else:
            leaf_key = str(relation["leaf_track_atom_id"])
            left_row = by_leaf_frame.get((leaf_key, left_anchor))
            right_row = by_leaf_frame.get((leaf_key, right_anchor))
            root_key = (
                str(left_row["source_root_track_atom_id"]) if left_row else ""
            )
        if left_row is None or right_row is None:
            raise ValueError(f"review relation references missing anchors: {relation}")
        if root_key != str(right_row["source_root_track_atom_id"]):
            raise ValueError(f"review relation crosses root scope: {relation['review_id']}")
        label = str(relation["label"])
        left_component = left_row.get("identity_component_id")
        right_component = right_row.get("identity_component_id")
        eligible = label != "uncertain" and isinstance(
            left_component, str
        ) and isinstance(right_component, str)
        exclusion_reason = None
        if label == "uncertain":
            exclusion_reason = "reviewed_uncertain"
        elif not eligible:
            exclusion_reason = "endpoint_not_in_safe_component"
        elif label == "same_identity" and left_component != right_component:
            raise ValueError(f"same relation crosses components: {relation['review_id']}")
        elif label == "different_identity" and left_component == right_component:
            raise ValueError(f"different relation is inside one component: {relation['review_id']}")

        private_case = {
            "case_id": f"component-edge-{index:03d}",
            "source": relation["source"],
            "review_id": relation["review_id"],
            "root_track_atom_id": root_key,
            "left_anchor": left_anchor,
            "right_anchor": right_anchor,
            "label": label,
            "gold_eligible": False,
            "provisional_metric_eligible": eligible,
            "exclusion_reason": exclusion_reason,
        }
        if not eligible:
            private_cases.append(private_case)
            continue

        side_rows = {
            "left": _sample_rows(
                by_component[left_component],
                left_anchor,
                "left",
                samples_per_side,
                max_frame_span,
            ),
            "right": _sample_rows(
                by_component[right_component],
                right_anchor,
                "right",
                samples_per_side,
                max_frame_span,
            ),
        }
        if not side_rows["left"] or not side_rows["right"]:
            raise ValueError(f"eligible relation has no temporal samples: {relation['review_id']}")
        if int(side_rows["left"][-1]["frame_idx"]) != left_anchor:
            raise ValueError(f"left anchor missing from temporal samples: {relation['review_id']}")
        if int(side_rows["right"][0]["frame_idx"]) != right_anchor:
            raise ValueError(f"right anchor missing from temporal samples: {relation['review_id']}")

        side_sample_ids = {}
        for side, selected_rows in side_rows.items():
            sample_ids = []
            for row in selected_rows:
                frame_idx = int(row["frame_idx"])
                frame_path = resolve_frame(frames_dir, frame_idx)
                if frame_path is None:
                    raise FileNotFoundError(f"missing component audit image: f{frame_idx}")
                if frame_idx not in frames_by_index:
                    image = cv2.imread(str(frame_path))
                    if image is None:
                        raise RuntimeError(f"cannot decode component audit image: {frame_path}")
                    height, width = image.shape[:2]
                    frames_by_index[frame_idx] = {
                        "frame_idx": frame_idx,
                        "source_path": str(frame_path),
                        "package_path": f"frames/f{frame_idx:06d}.jpg",
                        "width": width,
                        "height": height,
                        "sha256": sha256_file(frame_path),
                    }
                frame = frames_by_index[frame_idx]
                sample_id = safe_sample_id(root_key, frame_idx)
                source_tracklet_key = str(
                    row.get("source_tracklet_key", row.get("raw_tracklet_key", ""))
                )
                sample = {
                    "sample_id": sample_id,
                    "tracklet_key": root_key,
                    "source_tracklet_id": numeric_tracklet_id(source_tracklet_key),
                    "frame_idx": frame_idx,
                    "frame_path": frame["package_path"],
                    "frame_sha256": frame["sha256"],
                    "frame_size": [frame["width"], frame["height"]],
                    "bbox": clipped_box(row, frame["width"], frame["height"]),
                    "detection_score": float(row.get("score", 1.0)),
                }
                existing = samples_by_id.get(sample_id)
                if existing is not None and existing != sample:
                    raise ValueError(f"conflicting component sample: {sample_id}")
                samples_by_id[sample_id] = sample
                sample_ids.append(sample_id)
            side_sample_ids[side] = sample_ids
        private_case.update(
            {
                "left_component_id": left_component,
                "right_component_id": right_component,
                "left_sample_ids": side_sample_ids["left"],
                "right_sample_ids": side_sample_ids["right"],
                "left_anchor_sample_id": side_sample_ids["left"][-1],
                "right_anchor_sample_id": side_sample_ids["right"][0],
            }
        )
        private_cases.append(private_case)

    return (
        [samples_by_id[key] for key in sorted(samples_by_id)],
        private_cases,
        [frames_by_index[key] for key in sorted(frames_by_index)],
    )


def build_package(
    component_result: Path,
    frames_dir: Path,
    output: Path,
    samples_per_side: int = 8,
    max_frame_span: int = 24,
    *,
    competition: str,
) -> dict:
    if competition != "CBA":
        raise ValueError("competition must be CBA for this project")
    report, rows = _validate_component_result(component_result)
    samples, cases, frames = build_rows(
        report, rows, frames_dir, samples_per_side, max_frame_span
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "frames").mkdir(parents=True, exist_ok=True)
    for frame in frames:
        destination = output / frame["package_path"]
        shutil.copyfile(frame["source_path"], destination)
        if sha256_file(destination) != frame["sha256"]:
            raise RuntimeError(f"copied component frame checksum mismatch: {destination}")

    samples_path = output / "samples.jsonl"
    cases_path = output / "private_cases.jsonl"
    pose_tracks_path = output / "pose_tracks.jsonl"
    write_jsonl(samples_path, samples)
    write_jsonl(cases_path, cases)
    write_jsonl(
        pose_tracks_path,
        [
            {
                "sample_id": sample["sample_id"],
                "frame_idx": sample["frame_idx"],
                "obj_id": sample["source_tracklet_id"],
                "tracklet_key": sample["tracklet_key"],
                "x1": sample["bbox"][0],
                "y1": sample["bbox"][1],
                "x2": sample["bbox"][2],
                "y2": sample["bbox"][3],
            }
            for sample in samples
        ],
    )
    eligible = [case for case in cases if case["provisional_metric_eligible"]]
    labels = Counter(case["label"] for case in cases)
    eligible_labels = Counter(case["label"] for case in eligible)
    exclusions = Counter(
        case["exclusion_reason"] for case in cases if case["exclusion_reason"]
    )
    sources = Counter(case["source"] for case in cases)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "competition": competition,
        "provisional_single_review": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "metric_scope": "CBA3 cross-game development audit of reviewed safe components",
        "policy": {
            "feature_extractor_input": "samples.jsonl only; component membership and human relations stay in private_cases.jsonl",
            "eligible": "same/different relation with both anchors in checksum-bound safe components",
            "uncertain_or_unknown": "exclude from metrics without relabeling or forced connection",
            "threshold": "never derive a production threshold from provisional single-review components",
        },
        "parameters": {
            "samples_per_side": samples_per_side,
            "max_frame_span": max_frame_span,
            "sampling": "left anchor plus preceding component observations; right anchor plus following component observations",
        },
        "inputs": {
            "component_manifest": {
                "path": str(component_result / "manifest.json"),
                "sha256": sha256_file(component_result / "manifest.json"),
            },
            "identity_components": {
                "path": str(component_result / "identity_components.json"),
                "sha256": sha256_file(component_result / "identity_components.json"),
            },
            "component_tracklets": {
                "path": str(component_result / "component_tracklets.jsonl"),
                "sha256": sha256_file(component_result / "component_tracklets.jsonl"),
            },
            "frames_dir": str(frames_dir),
        },
        "outputs": {
            "samples.jsonl": sha256_file(samples_path),
            "private_cases.jsonl": sha256_file(cases_path),
            "pose_tracks.jsonl": sha256_file(pose_tracks_path),
        },
        "summary": {
            "reviewed_relations": len(cases),
            "eligible_relations": len(eligible),
            "excluded_relations": len(cases) - len(eligible),
            "reviewed_labels": dict(sorted(labels.items())),
            "eligible_labels": dict(sorted(eligible_labels.items())),
            "exclusion_reasons": dict(sorted(exclusions.items())),
            "relation_sources": dict(sorted(sources.items())),
            "unique_samples": len(samples),
            "unique_frames": len(frames),
            "mean_samples_per_eligible_side": round(
                sum(
                    len(case["left_sample_ids"]) + len(case["right_sample_ids"])
                    for case in eligible
                )
                / (2 * len(eligible)),
                6,
            )
            if eligible
            else None,
        },
        "frames": [
            {key: value for key, value in frame.items() if key != "source_path"}
            for frame in frames
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", choices=("CBA",), required=True)
    parser.add_argument("--component-result", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples-per-side", type=int, default=8)
    parser.add_argument("--max-frame-span", type=int, default=24)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_package(
        args.component_result,
        args.frames_dir,
        args.output,
        args.samples_per_side,
        args.max_frame_span,
        competition=args.competition,
    )
    print(json.dumps(manifest["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
