"""Evaluate gap and contiguous boundary detectors against a final review ledger.

Gap metrics cover the reviewed subset of raw-track gaps and report recall only
over known reviewed positives.  Contiguous labels cover detector candidates
only, so they support a precision audit but not full-split recall.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detect_track_atom_boundaries import sha256_file
from reconcile_simple_atom_review import LABELS


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def event_kind(event: dict) -> str:
    if "split_after_frame" in event:
        return "continuous"
    if "left_frame" in event and "right_frame" in event:
        return "gap"
    raise ValueError("boundary event lacks supported anchors")


def event_key(event: dict) -> str:
    kind = event_kind(event)
    tracklet_key = str(event["tracklet_key"])
    if kind == "continuous":
        return f"continuous|{tracklet_key}|{int(event['split_after_frame'])}"
    return f"gap|{tracklet_key}|{int(event['left_frame'])}|{int(event['right_frame'])}"


def index_unique(events: list[dict], name: str) -> dict[str, dict]:
    indexed = {}
    for event in events:
        key = event_key(event)
        if key in indexed:
            raise ValueError(f"duplicate {name} event: {key}")
        indexed[key] = event
    return indexed


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def classification_row(gold: dict, prediction: dict, predicted: bool) -> dict:
    eligible = gold.get("gold_eligible") is True
    label = gold.get("label")
    if not eligible:
        outcome = "excluded_ineligible"
    elif label == "different_identity":
        outcome = "tp" if predicted else "fn"
    elif label == "same_identity":
        outcome = "fp" if predicted else "tn"
    else:
        raise ValueError(f"eligible event has unsupported label: {label}")
    row = {
        "event_key": event_key(gold),
        "tracklet_key": str(gold["tracklet_key"]),
        "label": label,
        "gold_eligible": eligible,
        "predicted_boundary": predicted,
        "score": prediction.get("score"),
        "outcome": outcome,
    }
    if event_kind(gold) == "continuous":
        row["split_after_frame"] = int(gold["split_after_frame"])
    else:
        row["left_frame"] = int(gold["left_frame"])
        row["right_frame"] = int(gold["right_frame"])
    return row


def summarize(rows: list[dict]) -> dict:
    counts = {
        name: sum(row["outcome"] == name for row in rows)
        for name in ("tp", "fp", "fn", "tn", "excluded_ineligible")
    }
    precision = ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = ratio(counts["tp"], counts["tp"] + counts["fn"])
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = round(2 * precision * recall / (precision + recall), 6)
    return {
        "reviewed_events": len(rows),
        "eligible_events": len(rows) - counts["excluded_ineligible"],
        **counts,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def validate_gold(events: list[dict]) -> dict[str, dict]:
    indexed = index_unique(events, "gold")
    for key, event in indexed.items():
        if event.get("label") not in LABELS:
            raise ValueError(f"gold event has invalid label: {key}")
        eligible = event.get("gold_eligible")
        if not isinstance(eligible, bool):
            raise ValueError(f"gold event lacks boolean gold_eligible: {key}")
        if eligible and event["label"] == "uncertain":
            raise ValueError(f"uncertain gold event cannot be eligible: {key}")
    return indexed


def evaluate(
    gold_payload: dict,
    gap_payload: dict,
    continuous_payload: dict,
) -> dict:
    gold_events = gold_payload.get("events")
    gap_events = gap_payload.get("events")
    continuous_candidates = continuous_payload.get("candidates")
    if not isinstance(gold_events, list):
        raise ValueError("gold ledger events must be an array")
    if not isinstance(gap_events, list):
        raise ValueError("gap prediction events must be an array")
    if not isinstance(continuous_candidates, list):
        raise ValueError("continuous prediction candidates must be an array")
    gap_parameters = gap_payload.get("parameters")
    gap_detector_summary = gap_payload.get("summary")
    continuous_parameters = continuous_payload.get("parameters")
    continuous_detector_summary = continuous_payload.get("summary")
    if not isinstance(gap_parameters, dict) or not isinstance(
        gap_detector_summary, dict
    ):
        raise ValueError("gap predictions must include object parameters and summary")
    if not isinstance(continuous_parameters, dict) or not isinstance(
        continuous_detector_summary, dict
    ):
        raise ValueError(
            "continuous predictions must include object parameters and summary"
        )

    gold_by_key = validate_gold(gold_events)
    gap_by_key = index_unique(gap_events, "gap prediction")
    continuous_by_key = index_unique(continuous_candidates, "continuous prediction")
    if any(event_kind(row) != "gap" for row in gap_by_key.values()):
        raise ValueError("gap predictions contain a non-gap event")
    if any(event_kind(row) != "continuous" for row in continuous_by_key.values()):
        raise ValueError("continuous predictions contain a non-continuous event")
    if any(
        not isinstance(row.get("boundary_candidate"), bool)
        for row in gap_by_key.values()
    ):
        raise ValueError(
            "gap prediction events must include boolean boundary_candidate"
        )
    if any(
        row.get("boundary_candidate") is not True for row in continuous_by_key.values()
    ):
        raise ValueError(
            "continuous candidates must all be marked boundary_candidate=true"
        )
    gap_gold = {
        key: row for key, row in gold_by_key.items() if event_kind(row) == "gap"
    }
    continuous_gold = {
        key: row for key, row in gold_by_key.items() if event_kind(row) == "continuous"
    }

    missing_gap = sorted(set(gap_gold) - set(gap_by_key))
    if missing_gap:
        raise ValueError(f"reviewed gap events missing from predictions: {missing_gap}")
    gap_candidate_keys = {
        key for key, row in gap_by_key.items() if row.get("boundary_candidate") is True
    }
    unlabeled_gap_candidates = sorted(gap_candidate_keys - set(gap_gold))
    if unlabeled_gap_candidates:
        raise ValueError(
            f"gap candidates lack final review: {unlabeled_gap_candidates}"
        )
    if set(continuous_by_key) != set(continuous_gold):
        missing = sorted(set(continuous_by_key) - set(continuous_gold))
        extra = sorted(set(continuous_gold) - set(continuous_by_key))
        raise ValueError(
            f"continuous candidate review coverage mismatch: unreviewed={missing}, extra={extra}"
        )

    reported_gap_candidates = gap_detector_summary.get("boundary_candidates")
    if reported_gap_candidates != len(gap_candidate_keys):
        raise ValueError("gap summary candidate count does not match events")
    if gap_detector_summary.get("gap_events") != len(gap_events):
        raise ValueError("gap summary event count does not match events")
    reported_continuous_candidates = continuous_detector_summary.get(
        "boundary_candidates_after_suppression"
    )
    if reported_continuous_candidates != len(continuous_by_key):
        raise ValueError("continuous summary candidate count does not match candidates")

    gap_rows = [
        classification_row(gold, gap_by_key[key], key in gap_candidate_keys)
        for key, gold in sorted(gap_gold.items())
    ]
    continuous_rows = [
        classification_row(gold, continuous_by_key[key], True)
        for key, gold in sorted(continuous_gold.items())
    ]
    gap_summary = summarize(gap_rows)
    continuous_summary = summarize(continuous_rows)
    gap_summary.update(
        {
            "detector_gap_events": len(gap_events),
            "detector_candidates": len(gap_candidate_keys),
            "metric_scope": "precision covers all detector candidates; recall covers reviewed known positives only",
            "status": (
                "advisory_only_recall_gate_failed"
                if (gap_summary["recall"] or 0.0) < 0.9
                else "eligible_for_cross_window_validation"
            ),
        }
    )
    continuous_summary.update(
        {
            "evaluated_contiguous_splits": continuous_detector_summary.get(
                "evaluated_contiguous_splits"
            ),
            "detector_candidates": len(continuous_by_key),
            "metric_scope": "candidate-only precision audit; non-candidate splits are unreviewed, so recall is undefined",
            "recall": None,
            "f1": None,
            "status": (
                "advisory_only_no_confirmed_tp"
                if continuous_summary["tp"] == 0
                else "advisory_only_candidate_precision_measured"
            ),
        }
    )
    return {
        "schema_version": 1,
        "advisory_only": True,
        "production_change_allowed": False,
        "policy": "uncertain or ineligible labels are excluded from metrics and remain split operationally",
        "gap": {
            "detector_parameters": gap_parameters,
            "detector_input_summary": gap_detector_summary,
            "summary": gap_summary,
            "events": gap_rows,
        },
        "continuous": {
            "detector_parameters": continuous_parameters,
            "detector_input_summary": continuous_detector_summary,
            "summary": continuous_summary,
            "events": continuous_rows,
        },
    }


def build_report(
    gold_path: Path,
    gap_path: Path,
    continuous_path: Path,
    output: Path,
) -> dict:
    report = evaluate(
        load_json(gold_path), load_json(gap_path), load_json(continuous_path)
    )
    report["inputs"] = {
        "gold_ledger": {"path": str(gold_path), "sha256": sha256_file(gold_path)},
        "gap_predictions": {"path": str(gap_path), "sha256": sha256_file(gap_path)},
        "continuous_predictions": {
            "path": str(continuous_path),
            "sha256": sha256_file(continuous_path),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-ledger", required=True, type=Path)
    parser.add_argument("--gap-predictions", required=True, type=Path)
    parser.add_argument("--continuous-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        args.gold_ledger,
        args.gap_predictions,
        args.continuous_predictions,
        args.output,
    )
    print(
        json.dumps(
            {
                "gap": report["gap"]["summary"],
                "continuous": report["continuous"]["summary"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
