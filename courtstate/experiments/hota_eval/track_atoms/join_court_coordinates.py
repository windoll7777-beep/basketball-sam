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
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from detect_track_atom_boundaries import sha256_file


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracklets", type=Path, required=True)
    parser.add_argument("--court-tracks", type=Path, required=True)
    parser.add_argument("--court-h", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--game", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_court_enriched_package(
        tracklets_path=args.tracklets,
        court_tracks_path=args.court_tracks,
        court_h_path=args.court_h,
        output_dir=args.output_dir,
        game=args.game,
    )
    json.dump(manifest, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
