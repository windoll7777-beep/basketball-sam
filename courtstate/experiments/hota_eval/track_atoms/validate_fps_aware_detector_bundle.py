"""Validate and bind an FPS-aware blind detector bundle.

The validator fails closed when the frozen selection, materialized frames, or
detector parameters disagree.  It does not interpret detector candidates and
never opens identity labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file

FROZEN_THRESHOLDS = {
    "appearance_threshold": 0.38,
    "score_threshold": 0.55,
}


def load_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON report must be an object: {path}")
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _same_path(left: str, right: Path) -> bool:
    return Path(left).resolve() == right.resolve()


def _validate_materialization(
    selection: dict, materialization: dict, materialization_path: Path
) -> None:
    selected = selection["selection"]["selected"]
    start, end = selected["start"], selected["end"]
    summary = materialization.get("summary", {})
    _require(
        summary.get("first_frame") == start
        and summary.get("last_frame") == end
        and summary.get("unique_frames") == end - start + 1,
        "materialized frame range does not match the frozen selection",
    )
    _require(
        materialization.get("inputs", {}).get("video", {}).get("sha256")
        == selection["inputs"]["video"]["sha256"],
        "materialized video checksum does not match the frozen selection",
    )
    _require(
        materialization.get("inputs", {}).get("samples", {}).get("sha256")
        == selection.get("output", {}).get("frame_samples", {}).get("sha256"),
        "materialized sample checksum does not match the frozen selection",
    )

    frames = materialization.get("output", {}).get("frames")
    _require(isinstance(frames, list), "materialization has no frame ledger")
    _require(
        [row.get("frame_idx") for row in frames] == list(range(start, end + 1)),
        "materialized frame ledger is not the exact frozen interval",
    )
    for row in frames:
        relative = row.get("path")
        _require(isinstance(relative, str), "materialized frame path is missing")
        frame_path = materialization_path.parent / relative
        _require(frame_path.is_file(), f"materialized frame is missing: {frame_path}")
        _require(
            sha256_file(frame_path) == row.get("sha256"),
            f"materialized frame checksum mismatch: {frame_path}",
        )


def _validate_detector(
    *,
    name: str,
    report: dict,
    selection: dict,
    materialization_path: Path,
) -> int:
    selected = selection["selection"]["selected"]
    start, end = selected["start"], selected["end"]
    expected = selection["time_contract"]["target_parameters"][name]
    parameters = report.get("parameters", {})
    _require(
        all(parameters.get(key) == value for key, value in expected.items()),
        f"{name} parameters do not match the FPS time contract",
    )
    _require(
        all(parameters.get(key) == value for key, value in FROZEN_THRESHOLDS.items()),
        f"{name} thresholds do not match the frozen thresholds",
    )

    inputs = report.get("inputs", {})
    _require(
        inputs.get("tracklets", {}).get("sha256")
        == selection["inputs"]["tracklets"]["sha256"],
        f"{name} tracklet checksum does not match the frozen selection",
    )
    _require(
        inputs.get("frame_start") == start and inputs.get("frame_end") == end,
        f"{name} frame range does not match the frozen selection",
    )
    expected_frames_dir = materialization_path.parent / "frames"
    _require(
        isinstance(inputs.get("frames_dir"), str)
        and _same_path(inputs["frames_dir"], expected_frames_dir),
        f"{name} frames directory does not match the materialization",
    )
    _require(report.get("advisory_only") is True, f"{name} must be advisory-only")

    if name == "gap_detector":
        events = report.get("events")
        _require(isinstance(events, list), "gap detector events are missing")
        for event in events:
            _require(
                start
                <= event.get("left_frame", start - 1)
                < event.get("right_frame", end + 1)
                <= end,
                "gap detector event escapes the frozen interval",
            )
        _require(
            report.get("summary", {}).get("appearance_unavailable") == 0,
            "gap detector has unavailable appearance evidence",
        )
        return sum(event.get("boundary_candidate") is True for event in events)

    candidates = report.get("candidates")
    _require(isinstance(candidates, list), "continuous detector candidates are missing")
    for candidate in candidates:
        _require(
            start
            <= candidate.get("left_stable_frame", start - 1)
            < candidate.get("right_stable_frame", end + 1)
            <= end,
            "continuous detector candidate escapes the frozen interval",
        )
    summary = report.get("summary", {})
    _require(
        summary.get("appearance_unavailable_splits") == 0
        and summary.get("missing_frame_images") == 0,
        "continuous detector has unavailable frame or appearance evidence",
    )
    return len(candidates)


def validate_bundle(
    *,
    selection_path: Path,
    materialization_path: Path,
    gap_path: Path,
    continuous_path: Path,
) -> dict:
    for path in (selection_path, materialization_path, gap_path, continuous_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    selection = load_object(selection_path)
    materialization = load_object(materialization_path)
    gap = load_object(gap_path)
    continuous = load_object(continuous_path)

    for key in (
        "identity_labels_opened",
        "labels_used",
        "production_change_allowed",
        "training_allowed",
    ):
        _require(selection.get(key) is False, f"frozen selection must keep {key}=false")
    _require(
        selection.get("competition") == "CBA",
        "frozen selection competition must be CBA",
    )
    _require(
        selection.get("detector_outputs_opened") is False,
        "window was not frozen before detector outputs were opened",
    )
    _validate_materialization(selection, materialization, materialization_path)
    gap_candidates = _validate_detector(
        name="gap_detector",
        report=gap,
        selection=selection,
        materialization_path=materialization_path,
    )
    continuous_candidates = _validate_detector(
        name="continuous_detector",
        report=continuous,
        selection=selection,
        materialization_path=materialization_path,
    )
    selected = selection["selection"]["selected"]
    return {
        "schema_version": 1,
        "advisory_only": True,
        "evaluation_scope": selection["evaluation_scope"],
        "exposure_tier": selection["exposure_tier"],
        "final_test_eligible": selection["final_test_eligible"],
        "identity_labels_opened": False,
        "labels_used": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "validation": {
            "all_checks_passed": True,
            "frame_range": [selected["start"], selected["end"]],
            "materialized_frames_verified": selected["frame_count"],
            "gap_candidates": gap_candidates,
            "continuous_candidates": continuous_candidates,
        },
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in (
                ("selection", selection_path),
                ("materialization", materialization_path),
                ("gap_detector", gap_path),
                ("continuous_detector", continuous_path),
            )
        },
        "time_contract": selection["time_contract"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--materialization", required=True, type=Path)
    parser.add_argument("--gap", required=True, type=Path)
    parser.add_argument("--continuous", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = validate_bundle(
            selection_path=args.selection,
            materialization_path=args.materialization,
            gap_path=args.gap,
            continuous_path=args.continuous,
        )
    except (
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["validation"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
