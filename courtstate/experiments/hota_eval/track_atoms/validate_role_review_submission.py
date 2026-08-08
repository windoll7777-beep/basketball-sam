"""Validate and preserve one completed role blind review submission.

The reviewer exports answers from the HTML page as JSON.  This validator:

* checksum-verifies the package manifest and every output file;
* checks the submitted ``binding_sha256`` matches the package;
* requires every public ``review_id`` to be answered exactly once with a legal
  label, with illegal labels rejected rather than coerced;
* never turns ``uncertain``/missing answers into a role verdict — unanswered
  items stay ``unknown`` and are reported, never silently dropped;
* reports label counts by game and stratum from the *private* manifest (which
  is only read here, after the blind review is complete).

The imported decisions are still not production Gold: the package is
``advisory_only`` / ``gold_eligible=false`` / ``owner_single_review``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file

LABELS = ("player_candidate", "non_player_candidate", "unknown")


class RoleReviewValidationError(RuntimeError):
    """A submission or package is invalid."""


def _read_json(path: Path, description: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RoleReviewValidationError(
            f"{description} is unreadable: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise RoleReviewValidationError(f"{description} root must be a JSON object")
    return value


def _read_jsonl(path: Path, description: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RoleReviewValidationError(f"{description} is unreadable: {exc}") from exc
    rows: list[dict] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RoleReviewValidationError(
                f"{description} line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise RoleReviewValidationError(
                f"{description} line {line_number} must be a JSON object"
            )
        rows.append(row)
    return rows


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _verify_outputs(package: Path, manifest: dict) -> None:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise RoleReviewValidationError("manifest has no outputs")
    for name, expected in outputs.items():
        path = package / name
        if not path.is_file():
            raise RoleReviewValidationError(f"output missing: {name}")
        if sha256_file(path) != expected:
            raise RoleReviewValidationError(f"output checksum mismatch: {name}")


def validate_submission(
    *, package: Path, decisions_path: Path, output: Path
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    manifest_path = package / "manifest.json"
    manifest = _read_json(manifest_path, "role review manifest")
    valid_purposes = {
        "blind role gold review (dry-run format verification)",
        "blind role hard-sample review (owner-preselected frames)",
    }
    if manifest.get("purpose") not in valid_purposes:
        raise RoleReviewValidationError("manifest purpose is not a role review")
    for flag in ("advisory_only", "gold_eligible", "test10_opened"):
        if manifest.get(flag) is not True and manifest.get(flag) is not False:
            raise RoleReviewValidationError(f"manifest flag {flag} is invalid")
    if manifest.get("advisory_only") is not True:
        raise RoleReviewValidationError("package must remain advisory_only")
    if manifest.get("gold_eligible") is not False:
        raise RoleReviewValidationError("package must remain non-Gold")
    if manifest.get("test10_opened") is not False:
        raise RoleReviewValidationError("sealed test10 was opened")
    if manifest.get("competition") != "CBA":
        raise RoleReviewValidationError("package competition must be CBA")
    _verify_outputs(package, manifest)

    binding = manifest.get("binding_sha256")
    if not isinstance(binding, str) or len(binding) != 64:
        raise RoleReviewValidationError("manifest binding is invalid")

    decisions = _read_json(decisions_path, "decisions")
    submitted_binding = decisions.get("binding")
    if submitted_binding != binding:
        raise RoleReviewValidationError(
            "submitted binding does not match package binding"
        )
    raw_answers = decisions.get("answers")
    if not isinstance(raw_answers, dict):
        raise RoleReviewValidationError("decisions answers must be an object")

    try:
        public_items = json.loads((package / "review_items.json").read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RoleReviewValidationError(f"review items is unreadable: {exc}") from exc
    if not isinstance(public_items, list):
        raise RoleReviewValidationError("review_items.json must be a list")
    expected_ids = {str(item["review_id"]) for item in public_items}

    submitted_ids = set(str(key) for key in raw_answers)
    extra = submitted_ids - expected_ids
    if extra:
        raise RoleReviewValidationError(
            f"decisions contain review ids not in package: {sorted(extra)[:3]}"
        )

    private_rows = {
        str(row["review_id"]): row
        for row in _read_jsonl(package / "private_manifest.jsonl", "private manifest")
    }

    cleaned: dict[str, dict] = {}
    unanswered: list[str] = []
    illegal: list[str] = []
    for review_id in sorted(expected_ids):
        answer = raw_answers.get(review_id)
        if not isinstance(answer, dict) or answer.get("role") is None:
            # Unanswered stays explicit unknown; it is never dropped.
            unanswered.append(review_id)
            cleaned[review_id] = {"role": "unknown", "subtype": None}
            continue
        role = answer.get("role")
        if role not in LABELS:
            illegal.append(f"{review_id}={role}")
            cleaned[review_id] = {"role": "unknown", "subtype": None}
            continue
        subtype = answer.get("subtype")
        cleaned[review_id] = {"role": role, "subtype": subtype or None}

    if illegal:
        raise RoleReviewValidationError(
            f"decisions contain illegal labels: {illegal[:3]}"
        )

    by_game: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_stratum: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for review_id, verdict in cleaned.items():
        private = private_rows.get(review_id, {})
        by_game[str(private.get("game", "?"))][verdict["role"]] += 1
        by_stratum[str(private.get("stratum", "?"))][verdict["role"]] += 1

    def nested(counters: dict[str, collections.Counter]) -> dict[str, dict[str, int]]:
        return {key: dict(counter) for key, counter in sorted(counters.items())}

    summary = {
        "review_cases": len(expected_ids),
        "answered": len(expected_ids) - len(unanswered),
        "unanswered": len(unanswered),
        "by_game": nested(by_game),
        "by_stratum": nested(by_stratum),
    }
    result = {
        "schema_version": 1,
        "competition": "CBA",
        "package": str(package),
        "package_binding_sha256": binding,
        "decisions_sha256": sha256_file(decisions_path),
        "gold_eligible": False,
        "production_promotion_allowed": False,
        "training_allowed": False,
        "test10_opened": False,
        "review_tier": "owner_single_review",
        "independent_dual_review": False,
        "summary": summary,
        "decisions": cleaned,
    }
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "role_review_validation.json", result)
    # Archive the raw submission byte-for-byte so it cannot be silently edited.
    (output / "submitted_decisions.json").write_text(
        decisions_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = validate_submission(
        package=args.package,
        decisions_path=args.decisions,
        output=args.output,
    )
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
