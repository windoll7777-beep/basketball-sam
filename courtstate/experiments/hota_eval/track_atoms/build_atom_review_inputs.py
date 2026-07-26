"""Adapt identity-unassigned track atoms into safe box-review UI inputs.

Every stable atom receives a deterministic provisional numeric gid.  These
numbers are local UI handles, not global identities.  Transition rows with no
observable owner use gid 0 (uncertain), matching the box-review contract.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from detect_contiguous_track_drift import load_rows


def majority_team(rows: list[dict], minimum_fraction: float = 0.75) -> str:
    values = [row.get("observed_team") for row in rows if row.get("observed_team") in {"A", "B"}]
    if not values:
        return "unknown"
    value, count = Counter(values).most_common(1)[0]
    return str(value) if count / len(values) >= minimum_fraction else "unknown"


def contiguous_ranges(frames: list[int]) -> list[list[int]]:
    ranges: list[list[int]] = []
    for frame in sorted(set(frames)):
        if ranges and frame == ranges[-1][1] + 1:
            ranges[-1][1] = frame
        else:
            ranges.append([frame, frame])
    return ranges


def build_review_inputs(rows: list[dict]) -> tuple[list[dict], list[dict], dict[int, str]]:
    by_atom: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        atom_id = row.get("track_atom_id")
        if atom_id is not None:
            by_atom[str(atom_id)].append(row)

    atom_gid = {atom_id: index for index, atom_id in enumerate(sorted(by_atom), 1)}
    gid_atom = {gid: atom_id for atom_id, gid in atom_gid.items()}
    identities = []
    for atom_id, gid in sorted(atom_gid.items(), key=lambda item: item[1]):
        atom_rows = by_atom[atom_id]
        identities.append({
            "gid": gid,
            "team": majority_team(atom_rows),
            "number": None,
            "label": f"atom {atom_id}",
            "members": [atom_id],
            "frame_ranges": contiguous_ranges([int(row["frame_idx"]) for row in atom_rows]),
            "provisional_only": True,
        })

    prefill = []
    for index, row in enumerate(rows):
        atom_id = row.get("track_atom_id")
        gid = 0 if atom_id is None else atom_gid[str(atom_id)]
        output = {
            "frame_idx": int(row["frame_idx"]),
            "box_key": row.get("box_key") or f"atom:{int(row['frame_idx'])}:{index}",
            "gid": gid,
            "tracklet_key": row.get("raw_tracklet_key"),
            "track_atom_id": atom_id,
            "x1": float(row["x1"]),
            "y1": float(row["y1"]),
            "x2": float(row["x2"]),
            "y2": float(row["y2"]),
            "score": float(row.get("score", 1.0)),
            "team": "unknown" if gid == 0 else identities[gid - 1]["team"],
            "observed_team": row.get("observed_team"),
            "source": "atom_safe_provisional_prefill",
            "identity_assignment_status": "unknown_transition" if gid == 0 else "unassigned_atom",
        }
        if row.get("attrs") is not None:
            output["attrs"] = row["attrs"]
        prefill.append(output)
    prefill.sort(key=lambda row: (row["frame_idx"], row["gid"], row["box_key"]))
    return prefill, identities, gid_atom


def resolve_frame(frames_dir: Path, frame_idx: int) -> Path:
    for name in (f"f{frame_idx:06d}.jpg", f"f{frame_idx:04d}.jpg", f"f{frame_idx}.jpg"):
        path = frames_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"no frame image for {frame_idx} in {frames_dir}")


def write_thumbnails(
    rows: list[dict], identities: list[dict], frames_dir: Path, output: Path
) -> list[dict]:
    by_gid: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if int(row["gid"]) > 0:
            by_gid[int(row["gid"])].append(row)
    output.mkdir(parents=True, exist_ok=True)
    metadata = []
    for identity in identities:
        gid = int(identity["gid"])
        candidates = by_gid[gid]
        source = max(
            candidates,
            key=lambda row: (
                (float(row["x2"]) - float(row["x1"]))
                * (float(row["y2"]) - float(row["y1"]))
                * float(row.get("score", 1.0)),
                -int(row["frame_idx"]),
            ),
        )
        image = cv2.imread(str(resolve_frame(frames_dir, int(source["frame_idx"]))))
        if image is None:
            raise RuntimeError(f"cannot decode thumbnail frame {source['frame_idx']}")
        height, width = image.shape[:2]
        x1, y1, x2, y2 = (int(round(float(source[key]))) for key in ("x1", "y1", "x2", "y2"))
        pad_x = max(4, round((x2 - x1) * 0.12))
        pad_y = max(4, round((y2 - y1) * 0.06))
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            raise RuntimeError(f"empty thumbnail crop for provisional gid {gid}")
        scale = min(3.0, max(1.0, 320.0 / max(crop.shape[:2])))
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        crop_name = f"g{gid}.jpg"
        if not cv2.imwrite(str(output / crop_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise RuntimeError(f"cannot write thumbnail {crop_name}")
        metadata.append({
            "gid": gid,
            "label": identity["label"],
            "team": identity["team"],
            "freq": len(candidates),
            "crop": f"thumbs/{crop_name}",
            "source_frame": int(source["frame_idx"]),
            "source_track_atom_id": source["track_atom_id"],
        })
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-atoms", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_rows = load_rows(args.track_atoms)
    prefill, identities, gid_atom = build_review_inputs(source_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    thumbs = write_thumbnails(prefill, identities, args.frames_dir, args.output / "thumbs")
    files = {
        "prefill.json": prefill,
        "identities.json": identities,
        "atom_gid_map.json": {
            "policy": "numeric gids are provisional UI handles, never global identities",
            "gid_to_track_atom_id": {str(gid): atom_id for gid, atom_id in sorted(gid_atom.items())},
        },
        "gid_thumbs.json": thumbs,
        "gid_tags.json": {},
    }
    for name, payload in files.items():
        (args.output / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"wrote {len(prefill)} boxes, {len(identities)} provisional atoms, "
        f"{sum(row['gid'] == 0 for row in prefill)} uncertain boxes",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
