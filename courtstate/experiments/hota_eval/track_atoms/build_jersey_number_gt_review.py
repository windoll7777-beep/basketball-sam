"""Build an interactive jersey-number GT labeling page.

Input is a candidates JSON (see outputs/jnr-compare/clean-gt-30.json for the
schema): items with game/version/file plus an optional agent-suggested ``gt``.
The emitted HTML is self-contained except for image paths, which are written
relative to the output location; the reviewer types numbers (or marks
unreadable) and exports a JSONL for downstream scoring.  Fail-closed: any
missing crop or template aborts the build.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

TEMPLATE = Path(__file__).with_name("jersey_number_gt_template.html")
CROPS_ROOT = Path(__file__).resolve().parents[4] / "outputs" / "feature-fit" / "temporal-pairs-v1"


def build_gt_review(*, candidates: Path, output: Path, crops_root: Path = CROPS_ROOT) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f"template missing: {TEMPLATE}")
    spec = json.loads(candidates.read_text(encoding="utf-8"))
    items_in = spec.get("items")
    if not items_in:
        raise ValueError("candidates has no items")

    output.parent.mkdir(parents=True, exist_ok=True)
    items, suggest = [], {}
    for i, it in enumerate(items_in):
        crop = crops_root / it["game"] / it["version"] / "crops" / it["file"]
        if not crop.is_file():
            raise FileNotFoundError(f"crop missing: {crop}")
        items.append({
            "id": i,
            "file": it["file"],
            "game": it["game"],
            "version": it["version"],
            "path": os.path.relpath(crop, output.parent),
        })
        if "gt" in it:
            suggest[i] = it["gt"]

    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
    html = html.replace("__SUGGEST__", json.dumps(suggest, ensure_ascii=False))
    output.write_text(html, encoding="utf-8")
    return {"output": str(output), "items": len(items), "suggestions": len(suggest)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_gt_review(candidates=args.candidates, output=args.output)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
