"""Merge multiple blind review packages into one continuous review queue.

One page, one export: every question keeps its own package binding, so the
existing per-package importers consume the export unchanged after splitting
by source_binding_sha256.  Evidence images are hard-linked (no extra disk).
This is a display-layer consolidation: source packages stay untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from build_temporal_identity_benchmark import write_json
from detect_track_atom_boundaries import sha256_file

TEMPLATE = Path(__file__).with_name("merged_review_template.html")

FAMILY_LABELS = {
    "boundary": ["same_identity", "different_identity", "uncertain"],
    "integrity": ["pure_track", "impure_track", "uncertain"],
}


def _family_of(package_name: str) -> str:
    if any(
        token in package_name
        for token in ("whole-track", "atom-purity", "localized", "purity")
    ):
        return "integrity"
    return "boundary"


def build_merged_page(*, packages: list[Path], output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f"merged review template missing: {TEMPLATE}")

    queue = []
    package_infos = []
    order = 0
    for package in packages:
        manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
        binding = manifest.get("binding_sha256")
        if not isinstance(binding, str) or not binding:
            raise ValueError(f"package lacks binding: {package}")
        items = json.loads((package / "review_items.json").read_text(encoding="utf-8"))
        if len(items) != manifest.get("review_cases"):
            raise ValueError(f"package case count mismatch: {package}")
        name = package.name
        game = package.parent.parent.name.replace("gold-cba-", "")
        family = item_family = _family_of(name)
        for item in items:
            order += 1
            evidence = []
            for entry in item["evidence"]:
                source = package / entry["path"]
                if not source.is_file():
                    raise FileNotFoundError(f"missing evidence image: {source}")
                target = output / name / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    os.link(source, target)
                evidence.append({**entry, "path": f"{name}/{entry['path']}"})
            queue.append(
                {
                    "binding": binding,
                    "evidence": evidence,
                    "family": item.get("family", item_family),
                    "labels": item.get("labels") or FAMILY_LABELS[item_family],
                    "package": name,
                    "package_game": game,
                    "queue_order": order,
                    "review_id": item["review_id"],
                    "review_order": item["review_order"],
                }
            )
        package_infos.append(
            {"binding": binding, "cases": len(items), "game": game, "name": name}
        )
    if not queue:
        raise ValueError("no questions to merge")

    output.mkdir(parents=True, exist_ok=True)
    items_path = output / "merged_items.json"
    items_path.write_text(
        json.dumps(queue, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    namespace = hashlib.sha256(
        "|".join(info["binding"] for info in package_infos).encode()
    ).hexdigest()[:16]
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "__MERGED_NAMESPACE__", namespace
    ).replace(
        "__MERGED_DATA__", json.dumps(queue, ensure_ascii=False, sort_keys=True)
    )
    page_path = output / "index.html"
    page_path.write_text(html, encoding="utf-8")
    manifest = {
        "advisory_only": True,
        "merged_namespace": namespace,
        "outputs": {
            "index.html": sha256_file(page_path),
            "merged_items.json": sha256_file(items_path),
        },
        "packages": package_infos,
        "questions": len(queue),
        "schema_version": 1,
        "training_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_merged_page(packages=args.package, output=args.output)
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
    print(json.dumps({"questions": manifest["questions"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
