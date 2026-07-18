"""Tests for the R9 execution-contract smoke validator."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from validate_reid_smoke import validate


def edge(left: str, right: str, cost: float, *, appearance: float | None = None) -> dict:
    return {
        "left_tracklet_key": left,
        "right_tracklet_key": right,
        "allowed": True,
        "hard_rejection": None,
        "total_cost": cost,
        "appearance_available": appearance is not None,
        "appearance_cosine": appearance,
        "appearance_cost": None if appearance is None else 0.1,
        "decision": "accepted",
    }


def rejected_edge(left: str, right: str, reason: str) -> dict:
    return {
        "left_tracklet_key": left,
        "right_tracklet_key": right,
        "allowed": False,
        "hard_rejection": reason,
        "reasons": [reason],
        "decision": "rejected",
    }


def summary(key: str, team: str) -> dict:
    return {"tracklet_key": key, "team_id": team, "team_confidence": 1.0, "length": 10}


def t_real_appearance_and_exact_fallback_pass() -> None:
    baseline = [
        edge("0:1", "0:2", 0.2),
        edge("0:3", "0:4", 0.3),
        rejected_edge("0:1", "0:5", "cross_team"),
        rejected_edge("0:2", "0:6", "time_order"),
    ]
    appearance = [
        edge("0:1", "0:2", 0.25, appearance=0.8),
        edge("0:3", "0:4", 0.3),
        rejected_edge("0:1", "0:5", "cross_team"),
        rejected_edge("0:2", "0:6", "time_order"),
    ]
    tracks_a = [{"frame_idx": 1, "obj_id": 1, "global_id": 1}]
    tracks_b = [{"frame_idx": 1, "obj_id": 1, "global_id": 1, "embedding": [1.0, 0.0]}]
    summaries = [
        summary("0:1", "A"),
        summary("0:2", "A"),
        summary("0:3", "B"),
        summary("0:4", "B"),
        summary("0:5", "B"),
        summary("0:6", "B"),
    ]
    report = validate(baseline, appearance, tracks_a, tracks_b, summaries, require_appearance=True)
    assert report["passed"]
    assert report["counts"]["allowed_appearance_edges"] == 1
    assert report["counts"]["reliable_cross_team_pairs"] == 2
    assert report["counts"]["reliable_cross_team_rejections"] == 2
    assert report["counts"]["cross_team_gate_rejections"] == 1
    assert report["checks"]["reliable_cross_team_all_rejected"]
    assert report["checks"]["cross_team_rejection_reason_sound"]
    assert report["checks"]["missing_appearance_fallback_exact"]
    assert report["accuracy_metrics"]["status"] == "not_evaluated_without_frozen_gt"


def t_changed_missing_appearance_cost_fails() -> None:
    baseline = [edge("0:1", "0:2", 0.2)]
    appearance = [edge("0:1", "0:2", 0.3)]
    summaries = [summary("0:1", "A"), summary("0:2", "A")]
    report = validate(baseline, appearance, [], [], summaries)
    assert not report["passed"]
    assert not report["checks"]["missing_appearance_fallback_exact"]


def t_reliable_cross_team_allowed_fails() -> None:
    baseline = [edge("0:1", "0:2", 0.2)]
    appearance = [edge("0:1", "0:2", 0.2)]
    summaries = [summary("0:1", "A"), summary("0:2", "B")]
    report = validate(baseline, appearance, [], [], summaries)
    assert not report["passed"]
    assert report["counts"]["cross_team_allowed"] == 1
    assert not report["checks"]["reliable_cross_team_all_rejected"]


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
