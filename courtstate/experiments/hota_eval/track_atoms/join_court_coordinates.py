"""Join court-space coordinates back onto tracklet rows.

The court-space pipeline (`run_court_space_pipeline.py`) runs on a remote GPU
and emits `player_court_tracks.jsonl` (per-observation court_x/court_y +
court_region) and `court_H.jsonl` (per-shot homography + provenance).  Those
outputs are at full detection granularity and line up 1:1 with
`production-tracklets.jsonl`.  This joiner stitches them together so downstream
role/identity work can consume court evidence without re-reading the remote
package.

Discipline:

* the join key is ``(shot_id, tracklet_id, frame_idx)``; every tracklet row must
  find a court row or the join fails closed (no silent None fill that could be
  mistaken for "off-court");
* `court_region` is added explicitly: ``inside`` (real court_x/court_y),
  ``outside`` (player off-court / non-court figure — court_x/court_y stay None),
  so "outside" is never confused with "court missing";
* homography provenance (n_keypoints / n_sampled per shot) is attached per row
  as confidence provenance, never as a label;
* all inputs are checksum-bound; the output is a new versioned jsonl + manifest,
  never overwriting the frozen tracklets or court package;
* test10 is rejected anywhere it appears.

The opt-in v46 mode consumes exact per-frame homographies emitted by
``run_anchor_flow_court.py``.  It never uses nearest-frame or representative-H
fallback: ``h_source=unavailable`` remains explicit unknown advisory evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from detect_track_atom_boundaries import sha256_file
from courtstate.experiments.hota_eval.court_project_tracklets import (
    project_foot_to_court_status,
)


V46_H_SOURCES = frozenset(
    {"anchored", "flowed", "interpolated", "held", "unavailable"}
)


class CourtJoinError(RuntimeError):
    """A frozen input is invalid, incomplete, or has drifted."""


def _read_jsonl(path: Path, description: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CourtJoinError(f"{description} is unreadable: {exc}") from exc
    rows: list[dict] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CourtJoinError(
                f"{description} line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise CourtJoinError(
                f"{description} line {line_number} must be a JSON object"
            )
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _reject_test10(value: object, description: str) -> None:
    if "test10" in str(value).lower():
        raise CourtJoinError(f"sealed test10 is forbidden in {description}: {value}")


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise CourtJoinError(f"non-integer join key: {value!r}") from exc


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "None" or value == "":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # NaN -> None


def _validated_v46_h_index(
    h_rows: Iterable[Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Validate v46 per-frame H rows and return an exact-frame index."""
    index: dict[int, dict[str, Any]] = {}
    for raw in h_rows:
        try:
            frame_idx = _int(raw["frame_idx"])
        except KeyError as exc:
            raise CourtJoinError("v46 H row missing frame_idx") from exc
        if frame_idx < 0:
            raise CourtJoinError(f"v46 H frame_idx must be non-negative: {frame_idx}")
        if frame_idx in index:
            raise CourtJoinError(f"duplicate v46 H frame: {frame_idx}")
        source = str(raw.get("h_source", ""))
        if source not in V46_H_SOURCES:
            raise CourtJoinError(f"invalid v46 h_source for frame {frame_idx}: {source!r}")
        value = raw.get("H")
        if source == "unavailable":
            if value is not None:
                raise CourtJoinError(
                    f"v46 unavailable frame {frame_idx} must have H=null"
                )
            matrix = None
        else:
            if value is None:
                raise CourtJoinError(
                    f"v46 source {source} frame {frame_idx} requires a valid H"
                )
            try:
                matrix = np.asarray(value, dtype=float)
            except (TypeError, ValueError) as exc:
                raise CourtJoinError(
                    f"v46 frame {frame_idx} H is not numeric"
                ) from exc
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise CourtJoinError(
                    f"v46 frame {frame_idx} H must be finite 3x3"
                )
            if abs(float(np.linalg.det(matrix))) < 1e-12:
                raise CourtJoinError(f"v46 frame {frame_idx} H is singular")
        index[frame_idx] = {
            "H": matrix,
            "h_source": source,
            "inliers": raw.get("inliers"),
            "reprojection_err_px": raw.get("reprojection_err_px"),
        }
    return index


def project_tracklets_with_v46_h(
    *,
    tracklets: Iterable[Mapping[str, Any]],
    h_rows: Iterable[Mapping[str, Any]],
) -> list[dict]:
    """Project each tracklet foot using the v46 H at the exact global frame.

    No nearest-frame, representative-H, hold, or other fallback is allowed.
    ``unavailable`` remains explicit ``court_region=unknown`` advisory evidence.
    """
    h_index = _validated_v46_h_index(h_rows)
    projected: list[dict] = []
    seen_keys: set[tuple[int, int, int]] = set()
    for raw in tracklets:
        row = dict(raw)
        try:
            frame_idx = _int(row["frame_idx"])
            key = (_int(row["shot_id"]), _int(row["tracklet_id"]), frame_idx)
        except KeyError as exc:
            raise CourtJoinError(f"tracklet row missing join key: {exc.args[0]}") from exc
        if key in seen_keys:
            raise CourtJoinError(f"duplicate tracklet join key: {key}")
        seen_keys.add(key)
        h_info = h_index.get(frame_idx)
        if h_info is None:
            raise CourtJoinError(f"tracklet frame {frame_idx} has no v46 H row")
        source = h_info["h_source"]
        if source == "unavailable":
            court_x = court_y = None
            court_region = "unknown"
        else:
            try:
                court_x, court_y, court_region = project_foot_to_court_status(
                    h_info["H"], row
                )
            except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
                raise CourtJoinError(
                    f"cannot project tracklet at frame {frame_idx}: {exc}"
                ) from exc
        row.update(
            {
                "court_x": court_x,
                "court_y": court_y,
                "court_region": court_region,
                "h_source": source,
            }
        )
        projected.append(row)
    return projected


def _read_v46_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CourtJoinError(f"v46 manifest is unreadable or invalid: {exc}") from exc
    if not isinstance(manifest, dict):
        raise CourtJoinError("v46 manifest must be a JSON object")
    expected = {
        "advisory_only": True,
        "gold_eligible": False,
        "test10_opened": False,
    }
    for key, value in expected.items():
        if manifest.get(key) is not value:
            raise CourtJoinError(f"v46 manifest {key} must be {value!r}")
    return manifest


def join_court_to_tracklets(
    *,
    tracklets: Iterable[Mapping[str, Any]],
    court_rows: Iterable[Mapping[str, Any]],
    court_h: Iterable[Mapping[str, Any]],
) -> list[dict]:
    """Return tracklet rows enriched with court_x/court_y/court_region + H provenance.

    Fails closed if any tracklet row has no matching court row (a silent None
    would be indistinguishable from a genuine off-court None).  ``outside`` rows
    keep court_x/court_y as None but carry ``court_region="outside"`` so the
    off-court status is explicit.
    """
    court_index: dict[tuple[int, int, int], dict] = {}
    for row in court_rows:
        key = (_int(row["shot_id"]), _int(row["tracklet_id"]), _int(row["frame_idx"]))
        if key in court_index:
            raise CourtJoinError(f"duplicate court row for {key}")
        court_index[key] = dict(row)

    h_by_shot: dict[int, dict] = {}
    for h in court_h:
        shot = _int(h["shot_id"])
        if shot in h_by_shot:
            raise CourtJoinError(f"duplicate court_H for shot {shot}")
        h_by_shot[shot] = {
            "n_keypoints": h.get("n_keypoints"),
            "n_sampled": h.get("n_sampled"),
            "ref_frame": h.get("ref_frame"),
        }

    enriched: list[dict] = []
    for row in tracklets:
        key = (_int(row["shot_id"]), _int(row["tracklet_id"]), _int(row["frame_idx"]))
        match = court_index.get(key)
        if match is None:
            raise CourtJoinError(f"tracklet row has no court match: {key}")
        region = str(match.get("court_region", "unknown"))
        out = dict(row)
        out["court_x"] = _float_or_none(match.get("court_x"))
        out["court_y"] = _float_or_none(match.get("court_y"))
        out["court_region"] = region
        # Homography provenance: confidence in the projection, never a label.
        h = h_by_shot.get(key[0], {})
        out["court_h_n_keypoints"] = h.get("n_keypoints")
        out["court_h_n_sampled"] = h.get("n_sampled")
        enriched.append(out)
    return enriched


def build_court_enriched_package(
    *,
    tracklets_path: Path,
    court_tracks_path: Path,
    court_h_path: Path,
    output_dir: Path,
    game: str,
) -> dict:
    _reject_test10(game, "court join game")
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    tracklets = _read_jsonl(tracklets_path, "tracklets")
    court_rows = _read_jsonl(court_tracks_path, "court tracks")
    court_h = _read_jsonl(court_h_path, "court homography")
    if len(tracklets) != len(court_rows):
        raise CourtJoinError(
            f"row count mismatch: tracklets={len(tracklets)} court={len(court_rows)}"
        )

    enriched = join_court_to_tracklets(
        tracklets=tracklets, court_rows=court_rows, court_h=court_h
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    out_path = output_dir / "tracklets_court.jsonl"
    _write_jsonl(out_path, enriched)

    inside = sum(1 for r in enriched if r.get("court_region") == "inside")
    outside = sum(1 for r in enriched if r.get("court_region") == "outside")
    manifest = {
        "schema_version": 1,
        "competition": "CBA",
        "game": game,
        "purpose": "court-coordinate-enriched tracklets (advisory evidence)",
        "advisory_only": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "test10_opened": False,
        "row_count": len(enriched),
        "court_region_counts": {"inside": inside, "outside": outside},
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
                "rows": len(tracklets),
            },
            "court_tracks": {
                "path": str(court_tracks_path),
                "sha256": sha256_file(court_tracks_path),
                "rows": len(court_rows),
            },
            "court_h": {
                "path": str(court_h_path),
                "sha256": sha256_file(court_h_path),
                "shots": len(court_h),
            },
        },
        "outputs": {
            "tracklets_court.jsonl": sha256_file(out_path),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_v46_court_enriched_package(
    *,
    tracklets_path: Path,
    v46_h_path: Path,
    v46_manifest_path: Path,
    output_dir: Path,
    game: str,
) -> dict:
    """Build a versioned advisory package directly from v46 per-frame H."""
    for value, description in (
        (game, "court join game"),
        (tracklets_path, "tracklets path"),
        (v46_h_path, "v46 H path"),
        (v46_manifest_path, "v46 manifest path"),
        (output_dir, "output path"),
    ):
        _reject_test10(value, description)
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")

    tracklets = _read_jsonl(tracklets_path, "tracklets")
    h_rows = _read_jsonl(v46_h_path, "v46 homography")
    _read_v46_manifest(v46_manifest_path)
    if not tracklets:
        raise CourtJoinError("tracklets input is empty")
    projected = project_tracklets_with_v46_h(tracklets=tracklets, h_rows=h_rows)
    if projected and all(row["h_source"] == "unavailable" for row in projected):
        raise CourtJoinError("v46 homography is unavailable for every tracklet row")

    output_dir.mkdir(parents=True, exist_ok=False)
    out_path = output_dir / "tracklets_court.jsonl"
    _write_jsonl(out_path, projected)

    region_counts = {
        key: sum(row["court_region"] == key for row in projected)
        for key in ("inside", "outside", "unknown")
    }
    source_counts = {
        key: sum(row["h_source"] == key for row in projected)
        for key in sorted(V46_H_SOURCES)
        if any(row["h_source"] == key for row in projected)
    }
    manifest = {
        "schema_version": 2,
        "competition": "CBA",
        "game": game,
        "purpose": "v46 court-coordinate-enriched tracklets (advisory evidence)",
        "advisory_only": True,
        "gold_eligible": False,
        "production_change_allowed": False,
        "training_allowed": False,
        "test10_opened": False,
        "row_count": len(projected),
        "court_region_counts": region_counts,
        "h_source_counts": source_counts,
        "inputs": {
            "tracklets": {
                "path": str(tracklets_path),
                "sha256": sha256_file(tracklets_path),
                "rows": len(tracklets),
            },
            "v46_h": {
                "path": str(v46_h_path),
                "sha256": sha256_file(v46_h_path),
                "rows": len(h_rows),
            },
            "v46_manifest": {
                "path": str(v46_manifest_path),
                "sha256": sha256_file(v46_manifest_path),
            },
        },
        "outputs": {"tracklets_court.jsonl": sha256_file(out_path)},
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", type=Path, required=True)
    parser.add_argument("--court-tracks", type=Path)
    parser.add_argument("--court-h", type=Path)
    parser.add_argument("--v46-h", type=Path)
    parser.add_argument("--v46-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--game", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    legacy = args.court_tracks is not None or args.court_h is not None
    v46 = args.v46_h is not None or args.v46_manifest is not None
    if legacy == v46:
        raise CourtJoinError(
            "choose exactly one input mode: --court-tracks/--court-h or "
            "--v46-h/--v46-manifest"
        )
    if legacy:
        if args.court_tracks is None or args.court_h is None:
            raise CourtJoinError("legacy mode requires --court-tracks and --court-h")
        manifest = build_court_enriched_package(
            tracklets_path=args.tracklets,
            court_tracks_path=args.court_tracks,
            court_h_path=args.court_h,
            output_dir=args.output_dir,
            game=args.game,
        )
    else:
        if args.v46_h is None or args.v46_manifest is None:
            raise CourtJoinError("v46 mode requires --v46-h and --v46-manifest")
        manifest = build_v46_court_enriched_package(
            tracklets_path=args.tracklets,
            v46_h_path=args.v46_h,
            v46_manifest_path=args.v46_manifest,
            output_dir=args.output_dir,
            game=args.game,
        )
    json.dump(manifest, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
