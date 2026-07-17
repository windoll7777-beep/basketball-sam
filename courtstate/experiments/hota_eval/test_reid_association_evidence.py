"""R8 tests for auditable conservative appearance association."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import associate_global_motion as association


def summary(tracklet_id: int, start: int, end: int, team: str, embedding: list[float] | None) -> dict:
    return {
        "tracklet_key": f"1:{tracklet_id}",
        "shot_id": 1,
        "tracklet_id": tracklet_id,
        "start_frame": start,
        "end_frame": end,
        "length": 10,
        "cx_first": 100.0,
        "cy_first": 100.0,
        "cx_last": 100.0,
        "cy_last": 100.0,
        "vx_px": 0.0,
        "vy_px": 0.0,
        "team_id": team,
        "team_confidence": 1.0,
        "appearance_emb": embedding,
    }


def with_r8_flags(test) -> None:
    original = association.ALLOW_SAME_SHOT, association.USE_TEAM, association.USE_APPEARANCE
    association.ALLOW_SAME_SHOT = association.USE_TEAM = association.USE_APPEARANCE = True
    try:
        test()
    finally:
        association.ALLOW_SAME_SHOT, association.USE_TEAM, association.USE_APPEARANCE = original


def t_appearance_cannot_bypass_cross_team_rejection() -> None:
    def check() -> None:
        left = summary(1, 0, 9, "A", [1.0, 0.0])
        right = summary(2, 12, 20, "B", [1.0, 0.0])
        evidence = association.edge_components(left, right)
        assert not evidence["allowed"]
        assert evidence["hard_rejection"] == "cross_team"

    with_r8_flags(check)


def t_missing_appearance_exactly_matches_baseline() -> None:
    left = summary(1, 0, 9, "A", [1.0, 0.0])
    right = summary(2, 12, 20, "A", None)
    original_same, original_app = association.ALLOW_SAME_SHOT, association.USE_APPEARANCE
    association.ALLOW_SAME_SHOT = True
    try:
        association.USE_APPEARANCE = False
        baseline = association.edge_components(left, right)
        association.USE_APPEARANCE = True
        missing = association.edge_components(left, right)
    finally:
        association.ALLOW_SAME_SHOT, association.USE_APPEARANCE = original_same, original_app
    assert baseline["total_cost"] == missing["total_cost"]
    assert missing["appearance_available"] is False
    assert missing["appearance_cost"] is None


def t_edge_records_include_reciprocal_decision_evidence() -> None:
    def check() -> None:
        rows = [summary(1, 0, 9, "A", [1.0, 0.0]), summary(2, 12, 20, "A", [1.0, 0.0])]
        records = association.build_edge_records(rows)
        edges = [(0, 1, records[0]["total_cost"], records[0]["reasons"])]
        global_ids, qa = association.assign_global_ids(rows, edges)
        evidence = association.finalize_edge_records(rows, records, global_ids, qa)[0]
        assert evidence["reciprocal_best"] is True
        assert evidence["decision"] == "accepted"
        assert evidence["appearance_available"] is True
        assert evidence["appearance_cost"] < 1e-8

    with_r8_flags(check)


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        try:
            test()
            print(f"[OK] {test.__name__}", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {test.__name__}: {error}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
