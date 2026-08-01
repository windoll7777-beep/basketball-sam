"""Build a deterministic, label-separated package for GPU endpoint audits.

The public sample file contains only frame/box observations.  Final review
labels and detector outcomes remain in a separate private case ledger so the
feature extractor cannot condition on the answer.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

from detect_contiguous_track_drift import load_rows, tracklet_key_of
from detect_track_atom_boundaries import frame_of, resolve_frame, sha256_file
from evaluate_atom_boundary_detectors import event_key, event_kind, load_json


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def index_unique(events: list[dict], name: str) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for event in events:
        key = event_key(event)
        if key in indexed:
            raise ValueError(f"duplicate {name} event: {key}")
        indexed[key] = event
    return indexed


def safe_sample_id(tracklet_key: str, frame_idx: int) -> str:
    tracklet_slug = "".join(
        character if character.isalnum() else "-" for character in tracklet_key
    )
    return f"track-{tracklet_slug}-f{frame_idx:06d}"


def numeric_tracklet_id(tracklet_key: str) -> int:
    _, separator, value = tracklet_key.partition(":")
    if not separator:
        raise ValueError(f"endpoint tracklet key lacks shot separator: {tracklet_key}")
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"endpoint tracklet id is not numeric: {tracklet_key}"
        ) from error


def clipped_box(row: dict, width: int, height: int) -> list[int]:
    x1 = max(0, min(width, int(round(float(row["x1"])))))
    y1 = max(0, min(height, int(round(float(row["y1"])))))
    x2 = max(0, min(width, int(round(float(row["x2"])))))
    y2 = max(0, min(height, int(round(float(row["y2"])))))
    if x2 - x1 < 8 or y2 - y1 < 16:
        raise ValueError(
            f"endpoint box is too small after clipping: {tracklet_key_of(row)} f{frame_of(row)}"
        )
    return [x1, y1, x2, y2]


def descriptor_frames(prediction: dict, side: str) -> list[int]:
    features = prediction.get("features")
    if not isinstance(features, dict):
        raise ValueError(f"prediction lacks features: {event_key(prediction)}")
    values = features.get(f"{side}_descriptor_frames")
    if not isinstance(values, list) or not values:
        raise ValueError(
            f"prediction lacks {side} descriptor frames: {event_key(prediction)}"
        )
    frames = [int(value) for value in values]
    if len(frames) != len(set(frames)):
        raise ValueError(f"duplicate {side} descriptor frame: {event_key(prediction)}")
    return sorted(frames)


def validate_audit(audit: dict) -> tuple[list[dict], list[dict]]:
    if (
        audit.get("advisory_only") is not True
        or audit.get("production_change_allowed") is not False
    ):
        raise ValueError("detector audit must be advisory-only and production-blocked")
    gap_events = audit.get("gap", {}).get("events")
    continuous_events = audit.get("continuous", {}).get("events")
    if not isinstance(gap_events, list) or not isinstance(continuous_events, list):
        raise ValueError("detector audit must contain gap and continuous event arrays")
    for event in gap_events + continuous_events:
        if event.get("label") not in {
            "same_identity",
            "different_identity",
            "uncertain",
        }:
            raise ValueError(f"unsupported final label: {event_key(event)}")
        if not isinstance(event.get("gold_eligible"), bool):
            raise ValueError(f"event lacks boolean gold_eligible: {event_key(event)}")
        if event["label"] == "uncertain" and event["gold_eligible"]:
            raise ValueError(
                f"uncertain event cannot be Gold-eligible: {event_key(event)}"
            )
    return gap_events, continuous_events


def build_rows(
    audit: dict,
    gap_predictions: dict,
    continuous_predictions: dict,
    track_rows: list[dict],
    frames_dir: Path,
) -> tuple[list[dict], list[dict], list[dict]]:
    gap_audit, continuous_audit = validate_audit(audit)
    gap_source = gap_predictions.get("events")
    continuous_source = continuous_predictions.get("candidates")
    if not isinstance(gap_source, list) or not isinstance(continuous_source, list):
        raise ValueError("prediction inputs must contain event/candidate arrays")
    prediction_by_key = index_unique(gap_source + continuous_source, "prediction")
    audit_events = sorted(gap_audit + continuous_audit, key=event_key)
    if set(map(event_key, audit_events)) - set(prediction_by_key):
        missing = sorted(set(map(event_key, audit_events)) - set(prediction_by_key))
        raise ValueError(f"audit events missing source predictions: {missing}")

    track_by_key: dict[tuple[str, int], dict] = {}
    for row in track_rows:
        key = (tracklet_key_of(row), frame_of(row))
        if key in track_by_key:
            raise ValueError(f"duplicate track observation: {key}")
        track_by_key[key] = row

    samples_by_id: dict[str, dict] = {}
    frames_by_index: dict[int, dict] = {}
    cases = []
    for index, audited in enumerate(audit_events, 1):
        key = event_key(audited)
        prediction = prediction_by_key[key]
        tracklet_key = str(audited["tracklet_key"])
        side_sample_ids: dict[str, list[str]] = {}
        for side in ("left", "right"):
            side_ids = []
            for frame_idx in descriptor_frames(prediction, side):
                track_row = track_by_key.get((tracklet_key, frame_idx))
                if track_row is None:
                    raise ValueError(
                        f"missing endpoint observation: {tracklet_key} f{frame_idx}"
                    )
                frame_path = resolve_frame(frames_dir, frame_idx)
                if frame_path is None:
                    raise FileNotFoundError(f"missing endpoint image: f{frame_idx}")
                if frame_idx not in frames_by_index:
                    image = cv2.imread(str(frame_path))
                    if image is None:
                        raise RuntimeError(
                            f"cannot decode endpoint image: {frame_path}"
                        )
                    height, width = image.shape[:2]
                    frames_by_index[frame_idx] = {
                        "frame_idx": frame_idx,
                        "source_path": str(frame_path),
                        "package_path": f"frames/f{frame_idx:06d}.jpg",
                        "width": width,
                        "height": height,
                        "sha256": sha256_file(frame_path),
                    }
                frame_info = frames_by_index[frame_idx]
                sample_id = safe_sample_id(tracklet_key, frame_idx)
                sample = {
                    "sample_id": sample_id,
                    "tracklet_key": tracklet_key,
                    "source_tracklet_id": numeric_tracklet_id(tracklet_key),
                    "frame_idx": frame_idx,
                    "frame_path": frame_info["package_path"],
                    "frame_sha256": frame_info["sha256"],
                    "frame_size": [frame_info["width"], frame_info["height"]],
                    "bbox": clipped_box(
                        track_row, frame_info["width"], frame_info["height"]
                    ),
                    "detection_score": float(track_row.get("score", 1.0)),
                }
                existing = samples_by_id.get(sample_id)
                if existing is not None and existing != sample:
                    raise ValueError(f"conflicting endpoint sample: {sample_id}")
                samples_by_id[sample_id] = sample
                side_ids.append(sample_id)
            side_sample_ids[side] = side_ids

        case = {
            "case_id": f"boundary-{index:03d}",
            "event_key": key,
            "event_kind": event_kind(audited),
            "tracklet_key": tracklet_key,
            "label": audited["label"],
            "gold_eligible": audited["gold_eligible"],
            "detector_outcome": audited["outcome"],
            "predicted_boundary": audited["predicted_boundary"],
            "detector_score": audited.get("score"),
            "primary_error": audited["outcome"] in {"fn", "fp"},
            "left_sample_ids": side_sample_ids["left"],
            "right_sample_ids": side_sample_ids["right"],
        }
        for anchor in ("left_frame", "right_frame", "split_after_frame"):
            if anchor in audited:
                case[anchor] = int(audited[anchor])
        cases.append(case)

    samples = [samples_by_id[key] for key in sorted(samples_by_id)]
    frames = [frames_by_index[key] for key in sorted(frames_by_index)]
    return samples, cases, frames


def build_package(
    audit_path: Path,
    gap_path: Path,
    continuous_path: Path,
    tracklets_path: Path,
    frames_dir: Path,
    output: Path,
    *,
    competition: str,
) -> dict:
    if competition != "CBA":
        raise ValueError("competition must be CBA for this project")
    samples, cases, frames = build_rows(
        load_json(audit_path),
        load_json(gap_path),
        load_json(continuous_path),
        load_rows(tracklets_path),
        frames_dir,
    )
    output.mkdir(parents=True, exist_ok=True)
    packaged_frames = output / "frames"
    packaged_frames.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        destination = output / frame["package_path"]
        shutil.copyfile(frame["source_path"], destination)
        if sha256_file(destination) != frame["sha256"]:
            raise RuntimeError(f"copied frame checksum mismatch: {destination}")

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
    outcomes = Counter(case["detector_outcome"] for case in cases)
    labels = Counter(case["label"] for case in cases)
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "competition": competition,
        "training_allowed": False,
        "production_change_allowed": False,
        "policy": {
            "feature_extractor_input": "samples.jsonl only; private_cases.jsonl contains final labels",
            "uncertain": "exclude from metrics and keep the boundary split",
            "sam": "event-level only after box-contamination evidence; never full-window by default",
            "window_2": "development audit only; do not report retuned scores as held-out",
        },
        "feature_families": [
            "global_reid",
            "visible_part_reid",
            "quality_weighted_temporal_pooling",
        ],
        "inputs": {
            "detector_audit": {
                "path": str(audit_path),
                "sha256": sha256_file(audit_path),
            },
            "gap_predictions": {"path": str(gap_path), "sha256": sha256_file(gap_path)},
            "continuous_predictions": {
                "path": str(continuous_path),
                "sha256": sha256_file(continuous_path),
            },
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
            },
            "frames_dir": str(frames_dir),
        },
        "outputs": {
            "samples.jsonl": sha256_file(samples_path),
            "private_cases.jsonl": sha256_file(cases_path),
            "pose_tracks.jsonl": sha256_file(pose_tracks_path),
        },
        "summary": {
            "cases": len(cases),
            "primary_error_cases": sum(case["primary_error"] for case in cases),
            "confirmed_control_cases": sum(
                case["gold_eligible"] and not case["primary_error"] for case in cases
            ),
            "uncertain_cases": sum(case["label"] == "uncertain" for case in cases),
            "unique_samples": len(samples),
            "unique_frames": len(frames),
            "detector_outcomes": dict(sorted(outcomes.items())),
            "final_labels": dict(sorted(labels.items())),
        },
        "frames": [
            {key: value for key, value in frame.items() if key != "source_path"}
            for frame in frames
        ],
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", choices=("CBA",), required=True)
    parser.add_argument("--detector-audit", required=True, type=Path)
    parser.add_argument("--gap-predictions", required=True, type=Path)
    parser.add_argument("--continuous-predictions", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_package(
        args.detector_audit,
        args.gap_predictions,
        args.continuous_predictions,
        args.tracklets,
        args.frames_dir,
        args.output,
        competition=args.competition,
    )
    print(
        json.dumps(manifest["summary"], ensure_ascii=False, sort_keys=True), flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
