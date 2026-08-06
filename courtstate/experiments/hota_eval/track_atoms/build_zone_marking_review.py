"""Build a zone-marking review page for owner-marked impure raw tracks.

Replaces recursive purity bisection: the reviewer watches each impure track
once and marks rough identity-switch zones on a timeline.  The machine then
only asks adjacent-pair questions inside the marked zones (terminal exact
split) plus one purity re-confirmation per resulting segment.  This is a
display/interaction layer over frozen review evidence; no labels are embedded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_track_atom_boundaries import load_jsonl, sha256_file

TEMPLATE = Path(__file__).with_name("zone_review_template.html")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_zone_review(*, integrity_audit: Path, whole_track_package: Path, output: Path, tracks: list[str] | None = None) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f"zone review template missing: {TEMPLATE}")

    audit = _read_json(integrity_audit / "track_integrity_audit.json")
    if tracks:
        impure_keys = list(tracks)
    else:
        impure_keys = sorted(
            str(t["tracklet_key"])
            for t in audit.get("tracks", [])
            if t.get("label") == "impure_track"
        )
    if not impure_keys:
        raise ValueError("no impure tracks in integrity audit")

    private_rows = load_jsonl(whole_track_package / "private_manifest.jsonl")
    private_by_key = {str(r["tracklet_key"]): r for r in private_rows}
    items = _read_json(whole_track_package / "review_items.json")
    public_by_id = {item["review_id"]: item for item in items}
    package_manifest = _read_json(whole_track_package / "manifest.json")
    binding = package_manifest.get("binding_sha256")
    if not isinstance(binding, str) or not binding:
        raise ValueError("whole-track package lacks binding")

    questions = []
    private_out = []
    order = 0
    for key in impure_keys:
        private = private_by_key.get(key)
        if private is None:
            raise ValueError(f"impure track missing from whole-track package: {key}")
        order += 1
        review_id = private["review_id"]
        public = public_by_id.get(review_id)
        if public is None:
            raise ValueError(f"public item missing for {review_id}")
        evidence = [
            {
                "frame_idx": int(entry["source_frame_idx"]),
                "gap_before": bool(entry.get("gap_before")),
                "order": int(entry["order"]),
                "path": entry["path"],
            }
            for entry in private["evidence"]
        ]
        questions.append(
            {
                "evidence": evidence,
                "review_id": f"zone-{order:02d}",
                "review_order": order,
                "tracklet_key": key,
            }
        )
        private_out.append(
            {
                "review_id": f"zone-{order:02d}",
                "review_order": order,
                "source_review_id": review_id,
                "source_tracklet_key": key,
            }
        )

    output.mkdir(parents=True)
    for key in impure_keys:
        private = private_by_key[key]
        for entry in private["evidence"]:
            source = whole_track_package / entry["path"]
            target = output / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(source.read_bytes())
    items_path = output / "review_items.json"
    items_path.write_text(
        json.dumps(questions, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    zone_binding = sha256_file(items_path)
    page = TEMPLATE.read_text(encoding="utf-8").replace(
        "__ZONE_BINDING__", zone_binding
    ).replace("__ZONE_DATA__", json.dumps(questions, ensure_ascii=False, sort_keys=True))
    page_path = output / "index.html"
    page_path.write_text(page, encoding="utf-8")
    private_path = output / "private_manifest.jsonl"
    write_jsonl(private_path, private_out)
    manifest = {
        "advisory_only": True,
        "binding_sha256": zone_binding,
        "inputs": {
            "integrity_audit": {
                "path": str(integrity_audit / "track_integrity_audit.json"),
                "sha256": sha256_file(integrity_audit / "track_integrity_audit.json"),
            },
            "whole_track_package": {
                "binding_sha256": binding,
                "path": str(whole_track_package / "manifest.json"),
                "sha256": sha256_file(whole_track_package / "manifest.json"),
            },
        },
        "outputs": {
            "index.html": sha256_file(page_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "review_items.json": sha256_file(items_path),
        },
        "purpose": "zone-marking review of impure tracks (replaces purity bisection)",
        "review_cases": len(questions),
        "schema_version": 1,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrity-audit", required=True, type=Path)
    parser.add_argument("--whole-track-package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tracks", default=None, help="comma-separated tracklet keys override")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_zone_review(
            integrity_audit=args.integrity_audit,
            whole_track_package=args.whole_track_package,
            output=args.output,
            tracks=args.tracks.split(",") if args.tracks else None,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"review_cases": manifest["review_cases"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
