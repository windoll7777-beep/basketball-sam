"""Open training_allowed on a readiness-Gate-ready seed after human approval.

This is the only sanctioned way to flip the lock: every flag is verified
closed before opening, every affected checksum is recomputed, and the human
decision is recorded with provenance.  The script never creates new evidence
and never touches review/Gold chains; it only opens an already-Gold seed and
its bound sources.  Re-run the readiness audit afterwards to confirm ready.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from build_temporal_identity_benchmark import write_json, write_jsonl
from detect_track_atom_boundaries import load_jsonl, sha256_file


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _flip_json_flag(path: Path, decision: dict) -> None:
    payload = _read_json(path)
    if payload.get("training_allowed") is not False:
        raise ValueError(f"refuse to open: training flag not closed: {path}")
    payload["training_allowed"] = True
    payload["training_allowed_decision"] = decision
    write_json(path, payload)


def _flip_jsonl_flag(path: Path) -> None:
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"refuse to open empty ledger: {path}")
    for row in rows:
        if row.get("training_allowed") is not False:
            raise ValueError(f"refuse to open: ledger row flag not closed: {path}")
    write_jsonl(path, [{**row, "training_allowed": True} for row in rows])


def open_training_allowed(*, seed: Path, approved_by: str, note: str) -> dict:
    manifest_path = seed / "manifest.json"
    pairs_path = seed / "private_pairs.jsonl"
    if not manifest_path.is_file() or not pairs_path.is_file():
        raise FileNotFoundError(f"seed lacks manifest/private_pairs: {seed}")
    manifest = _read_json(manifest_path)
    sources = (manifest.get("inputs") or {}).get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("seed manifest has no bound sources")

    decision = {
        "approved_by": approved_by,
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "note": note,
    }

    rebound_sources = []
    for source in sources:
        source_manifest_path = Path(str(source["manifest"]["path"]))
        source_eval_path = Path(str(source["evaluation"]["path"]))
        source_ledger_path = Path(str(source["private_cases"]["path"]))
        for key, path in (
            ("manifest", source_manifest_path),
            ("evaluation", source_eval_path),
            ("private_cases", source_ledger_path),
        ):
            if sha256_file(path) != source[key]["sha256"]:
                raise ValueError(f"bound source checksum mismatch: {path}")
        _flip_jsonl_flag(source_ledger_path)
        source_manifest = _read_json(source_manifest_path)
        outputs = source_manifest.get("outputs") or {}
        if source_ledger_path.name in outputs:
            outputs[source_ledger_path.name] = sha256_file(source_ledger_path)
        write_json(source_manifest_path, source_manifest)
        _flip_json_flag(source_manifest_path, decision)
        _flip_json_flag(source_eval_path, decision)
        rebound_sources.append(
            {
                **source,
                "evaluation": {
                    "path": str(source_eval_path),
                    "sha256": sha256_file(source_eval_path),
                },
                "manifest": {
                    "path": str(source_manifest_path),
                    "sha256": sha256_file(source_manifest_path),
                },
                "private_cases": {
                    "path": str(source_ledger_path),
                    "sha256": sha256_file(source_ledger_path),
                },
            }
        )

    _flip_jsonl_flag(pairs_path)
    manifest["inputs"]["sources"] = rebound_sources
    outputs = manifest.get("outputs") or {}
    if "private_pairs.jsonl" in outputs:
        outputs["private_pairs.jsonl"] = sha256_file(pairs_path)
    write_json(manifest_path, manifest)
    _flip_json_flag(manifest_path, decision)

    record = {
        "approved_by": decision["approved_by"],
        "decided_at": decision["decided_at"],
        "note": decision["note"],
        "scope": {
            "seed_manifest": str(manifest_path),
            "sources": [
                source["manifest"]["path"] for source in rebound_sources
            ],
        },
        "schema_version": 1,
    }
    write_json(seed / "training-decision-v1.json", record)
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=Path)
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--note", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        record = open_training_allowed(
            seed=args.seed, approved_by=args.approved_by, note=args.note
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
    print(json.dumps({"decision_record": str(record["scope"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
