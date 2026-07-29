"""Freeze a label-blind cross-domain track-atom window with an FPS contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_contiguous_track_drift import load_rows
from detect_track_atom_boundaries import sha256_file
from fps_time_contract import REFERENCE_FPS, build_time_contract
from select_blind_track_atom_window import select

EXPOSURE_TIERS = {
    "unseen": {
        "evaluation_scope": "frozen_test_candidate",
        "final_test_eligible": True,
    },
    "unreviewed_predictions_only": {
        "evaluation_scope": "parameter_frozen_cross_domain_audit",
        "final_test_eligible": False,
    },
    "reviewed_or_tuned": {
        "evaluation_scope": "development_audit",
        "final_test_eligible": False,
    },
}


def frame_samples(game_id: str, selected: dict) -> list[dict]:
    start = selected.get("start")
    end = selected.get("end")
    if not isinstance(start, int) or not isinstance(end, int) or end < start:
        raise ValueError("selected window has an invalid frame range")
    return [
        {
            "frame_idx": frame_idx,
            "frame_path": f"source/f{frame_idx:06d}.jpg",
            "sample_id": f"{game_id}-audit-frame-{frame_idx:06d}",
        }
        for frame_idx in range(start, end + 1)
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _load_shots(
    path: Path, video_frames: int
) -> tuple[list[dict], list[tuple[int, int]]]:
    shots = load_rows(path)
    if video_frames < 2 or not shots:
        raise ValueError("video_frames must be >=2 and shots must be non-empty")
    ordered = sorted(shots, key=lambda row: row.get("start_frame", -1))
    expected_start = 0
    live_ranges = []
    excluded = []
    seen_ids = set()
    for shot in ordered:
        shot_id = shot.get("shot_id")
        start = shot.get("start_frame")
        end = shot.get("end_frame")
        kind = shot.get("kind")
        if (
            not isinstance(shot_id, int)
            or shot_id in seen_ids
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start != expected_start
            or end < start
            or kind not in {"live", "nonlive"}
        ):
            raise ValueError("shots must uniquely and contiguously cover the video")
        seen_ids.add(shot_id)
        (live_ranges if kind == "live" else excluded).append((start, end))
        expected_start = end + 1
    if expected_start != video_frames or not live_ranges:
        raise ValueError("shots do not cover the declared video frame count")
    return ordered, excluded


def freeze_audit(
    *,
    competition: str,
    game_id: str,
    video_path: Path,
    tracklets_path: Path,
    shots_path: Path,
    video_frames: int,
    fps: float,
    reference_fps: float,
    exposure_tier: str,
    top_k: int,
) -> dict:
    if competition != "CBA":
        raise ValueError("competition must be CBA for this project")
    if not game_id or exposure_tier not in EXPOSURE_TIERS:
        raise ValueError("game_id and a supported exposure_tier are required")
    for path in (video_path, tracklets_path, shots_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    shots, excluded = _load_shots(shots_path, video_frames)
    contract = build_time_contract(fps, reference_fps)
    window_frames = contract["target_parameters"]["selection"]["window_frames"]
    selection = select(
        load_rows(tracklets_path),
        candidate_range=(0, video_frames - 1),
        window_frames=window_frames,
        stride=1,
        excluded=excluded,
        contact_ioa=0.10,
        high_ioa=0.30,
        top_k=top_k,
    )
    exposure = EXPOSURE_TIERS[exposure_tier]
    return {
        "schema_version": 1,
        "advisory_only": True,
        "detector_outputs_opened": False,
        "evaluation_scope": exposure["evaluation_scope"],
        "exposure_tier": exposure_tier,
        "final_test_eligible": exposure["final_test_eligible"],
        "competition": competition,
        "game_id": game_id,
        "identity_labels_opened": False,
        "labels_used": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "inputs": {
            "shots": {"path": str(shots_path), "sha256": sha256_file(shots_path)},
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
            },
            "video": {"path": str(video_path), "sha256": sha256_file(video_path)},
        },
        "frame_contract": {
            "fps": float(fps),
            "shot_count": len(shots),
            "video_frames": video_frames,
        },
        "time_contract": contract,
        "selection": selection,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", choices=("CBA",), required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--shots", required=True, type=Path)
    parser.add_argument("--video-frames", required=True, type=int)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--reference-fps", type=float, default=REFERENCE_FPS)
    parser.add_argument(
        "--exposure-tier", choices=sorted(EXPOSURE_TIERS), required=True
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--frame-samples", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = freeze_audit(
            competition=args.competition,
            game_id=args.game_id,
            video_path=args.video,
            tracklets_path=args.tracklets,
            shots_path=args.shots,
            video_frames=args.video_frames,
            fps=args.fps,
            reference_fps=args.reference_fps,
            exposure_tier=args.exposure_tier,
            top_k=args.top_k,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.frame_samples is not None:
        samples = frame_samples(args.game_id, report["selection"]["selected"])
        write_jsonl(args.frame_samples, samples)
        report["output"] = {
            "frame_samples": {
                "path": str(args.frame_samples),
                "sha256": sha256_file(args.frame_samples),
            }
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["selection"]["selected"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
