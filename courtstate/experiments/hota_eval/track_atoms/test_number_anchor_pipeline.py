"""Pure-logic tests for number_anchor_pipeline: lock, exclusion, attach, render.

No pose model, no LR training, no API calls — the heavy stages are covered by
the test9 end-to-end validation run, not here.
"""

from __future__ import annotations

import collections

import pytest

from number_anchor_pipeline import (
    aggregate_digit_bouts,
    assign_identities,
    attach_to_anchors,
    build_render_rows,
    build_safe_assignments,
    candidate_number_for_digits,
    enrich_subject_safe_votes,
    full_read_vote_counts,
    load_spans,
    load_teams,
    lock_numbers,
    lock_strong_numbers,
    max_neighbor_overlap,
    select_top_k_frames,
    spans_overlap,
)


def _vote(key: str, raw: str) -> dict:
    return {"tracklet_key": key, "raw": raw}


# ------------------------------------------------------------------ lock rule


def test_lock_requires_two_unique_full_reads():
    rows = [_vote("g::t1", "14"), _vote("g::t1", "14"), _vote("g::t1", "--")]
    counts = full_read_vote_counts(rows)
    locks, detail = lock_numbers(counts)
    assert locks == {"g::t1": 14}
    assert detail["g::t1"] == {14: 2}


def test_lock_ignores_partial_and_abstain_reads():
    # "-5" (single digit), "--" (unreadable), "-1" (legacy abstain) never count.
    rows = [_vote("g::t1", "-5"), _vote("g::t1", "-5"), _vote("g::t1", "--"), _vote("g::t1", "-1")]
    assert full_read_vote_counts(rows) == {}


def test_lock_rejects_tie_and_single_vote():
    counts = {
        "g::t1": collections.Counter({14: 2, 15: 2}),  # tie -> no lock
        "g::t2": collections.Counter({7: 1}),          # single vote -> no lock
        "g::t3": collections.Counter({20: 3}),         # uncontested -> lock
    }
    locks, _ = lock_numbers(counts)
    assert locks == {"g::t3": 20}


def test_lock_rejects_conflicting_number_even_with_majority():
    locks, _ = lock_numbers({"g::t3": collections.Counter({20: 3, 24: 1})})
    assert locks == {}


def test_lock_min_votes_configurable():
    counts = {"g::t1": collections.Counter({9: 3})}
    assert lock_numbers(counts, min_votes=4)[0] == {}
    assert lock_numbers(counts, min_votes=3)[0] == {"g::t1": 9}


# ------------------------------------------------------------------ mutual exclusion


SPANS = {1: [0, 35], 2: [0, 100], 14: [80, 155], 19: [124, 258], 22: [188, 261]}


def test_same_team_same_number_nonoverlap_is_one_identity():
    locks = {"g::t1": 20, "g::t19": 20}
    identities, pending = assign_identities(
        locks, {1: "B", 19: "B"}, SPANS, roles={1: "player", 19: "player"},
    )
    assert list(identities) == ["B#20"]
    assert identities["B#20"]["tracklets"] == [1, 19]
    assert identities["B#20"]["span_overlap"] is False
    assert pending == {}


def test_same_team_same_number_overlap_fails_closed():
    locks = {"g::t2": 14, "g::t14": 14}
    identities, pending = assign_identities(
        locks, {2: "A", 14: "A"}, SPANS, roles={2: "player", 14: "player"},
    )
    assert identities == {}
    assert set(pending) == {2, 14}
    assert pending[2]["reason"] == "number_overlap_conflict"


def test_same_team_same_number_overlap_needs_exact_manual_waiver():
    locks = {"g::t2": 14, "g::t14": 14}
    identities, pending = assign_identities(
        locks, {2: "A", 14: "A"}, SPANS, roles={2: "player", 14: "player"},
        overlap_waivers={frozenset((2, 14))},
    )
    assert pending == {}
    assert identities["A#14"]["tracklets"] == [2, 14]
    assert identities["A#14"]["decision_tier"] == "manual_waiver"


def test_different_teams_same_number_are_independent():
    locks = {"g::t2": 14, "g::t14": 14}
    identities, pending = assign_identities(
        locks, {2: "A", 14: "B"}, SPANS, roles={2: "player", 14: "player"},
    )
    assert set(identities) == {"A#14", "B#14"}
    assert identities["A#14"]["tracklets"] == [2]
    assert identities["B#14"]["tracklets"] == [14]
    assert pending == {}


def test_missing_team_file_keeps_every_lock_pending():
    locks = {"g::t2": 14, "g::t14": 14}
    identities, pending = assign_identities(
        locks, {}, SPANS, roles={2: "player", 14: "player"},
    )
    assert identities == {}
    assert set(pending) == {2, 14}
    assert {row["reason"] for row in pending.values()} == {"team_unknown"}


def test_non_player_role_cannot_become_number_anchor():
    identities, pending = assign_identities(
        {"g::t17": 21}, {17: "A"}, {17: [0, 10]}, roles={17: "referee"},
    )
    assert identities == {}
    assert pending[17]["reason"] == "role_not_player"


def test_missing_role_is_unknown_not_implicitly_player():
    identities, pending = assign_identities(
        {"g::t1": 20}, {1: "B"}, {1: [0, 10]}, roles=None,
    )
    assert identities == {}
    assert pending[1]["role"] == "role_unknown"


def test_load_teams_majority_and_blank_rows_ignored():
    rows = [
        {"tracklet_id": 1, "team": "A"}, {"tracklet_id": 1, "team": "A"},
        {"tracklet_id": 1, "team": "A"}, {"tracklet_id": 1, "team": "A"},
        {"tracklet_id": 1, "team": "B"}, {"tracklet_id": 2, "team": ""},
    ]
    assert load_teams(rows) == {1: "A"}
    assert load_teams(None) == {}


def test_load_teams_rejects_frequent_flip():
    rows = [
        *[{"tracklet_id": 2, "team": "A"} for _ in range(6)],
        *[{"tracklet_id": 2, "team": "B"} for _ in range(4)],
    ]
    assert load_teams(rows) == {}


def test_spans_overlap_boundaries():
    assert spans_overlap([0, 10], [10, 20]) is True
    assert spans_overlap([0, 9], [10, 20]) is False


# ------------------------------------------------------------------ attach rule


def test_attach_picks_nearest_anchor_below_threshold():
    scores = {(5, 2): 0.4, (5, 22): -0.9, (5, 9): 1.5}
    anchors = {2: "A#14", 22: "A#14", 9: "A#77"}
    proposals, pending = attach_to_anchors([5], anchors, lambda a, b: scores[(a, b)], -0.62)
    assert proposals[5]["identity"] == "A#14"
    assert proposals[5]["anchor_tracklet"] == 22
    assert proposals[5]["score"] == -0.9
    assert proposals[5]["below_threshold"] is True
    assert proposals[5]["margin_to_second"] == 1.3
    assert proposals[5]["top_candidates"][0] == {
        "identity": "A#14", "anchor_tracklet": 22, "score": -0.9,
    }
    assert proposals[5]["decision"] == "manual_review_required"
    assert pending == [5]


def test_attach_above_threshold_stays_pending():
    anchors = {2: "A#14"}
    proposals, pending = attach_to_anchors([5], anchors, lambda a, b: -0.1, -0.62)
    assert proposals[5]["below_threshold"] is False
    assert pending == [5]


def test_attach_missing_score_stays_pending():
    anchors = {2: "A#14"}
    attachments, pending = attach_to_anchors([5], anchors, lambda a, b: None, -0.62)
    assert attachments == {}
    assert pending == [5]


# ------------------------------------------------------------------ render rows


def test_render_rows_use_unique_internal_ids_and_keep_number_metadata():
    rows = [
        {"tracklet_id": 2, "frame_idx": 0, "obj_id": 2, "x1": 0, "y1": 0, "x2": 1, "y2": 1},
        {"tracklet_id": 7, "frame_idx": 0, "obj_id": 7, "x1": 0, "y1": 0, "x2": 1, "y2": 1},
    ]
    out = build_render_rows(rows, {
        2: {"identity_id": "A#14", "jersey_number": 14,
            "team": "A", "decision_tier": "auto_number"},
    })
    assert out[0]["obj_id"] != 14
    assert out[0]["jersey_number"] == 14 and out[0]["team"] == "A"
    assert out[0]["identity_id"] == "A#14"
    assert out[1]["team"] == "U" and out[1]["decision_tier"] == "pending"
    assert out[0]["obj_id"] != out[1]["obj_id"]


def test_render_rows_same_number_different_teams_never_collide():
    rows = [
        {"tracklet_id": 2, "frame_idx": 0, "obj_id": 2},
        {"tracklet_id": 14, "frame_idx": 0, "obj_id": 14},
    ]
    out = build_render_rows(rows, {
        2: {"identity_id": "A#14", "jersey_number": 14, "team": "A"},
        14: {"identity_id": "B#14", "jersey_number": 14, "team": "B"},
    })
    assert out[0]["jersey_number"] == out[1]["jersey_number"] == 14
    assert out[0]["obj_id"] != out[1]["obj_id"]


def test_render_rows_reject_same_identity_twice_in_one_frame():
    rows = [
        {"tracklet_id": 2, "frame_idx": 0, "obj_id": 2},
        {"tracklet_id": 14, "frame_idx": 0, "obj_id": 14},
    ]
    assignments = {
        tid: {"identity_id": "A#14", "jersey_number": 14, "team": "A"}
        for tid in (2, 14)
    }
    with pytest.raises(ValueError, match="multiple observations"):
        build_render_rows(rows, assignments)


# ------------------------------------------------------------------ roster + bout evidence


def test_partial_digit_requires_unique_roster_interpretation():
    assert candidate_number_for_digits((None, 5), [5, 7, 20]) == 5
    assert candidate_number_for_digits((None, 5), [5, 15, 25]) is None
    assert candidate_number_for_digits((2, None), [5, 20, 25]) is None
    assert candidate_number_for_digits((2, 5), [5, 20, 25]) == 25
    assert candidate_number_for_digits((8, 3), [5, 20, 25]) is None


def test_consecutive_frames_count_as_one_bout_not_many_votes():
    rows = [
        {"tracklet_key": "g::t27", "frame_idx": frame, "raw": "22"}
        for frame in range(100, 130)
    ]
    counts, detail = aggregate_digit_bouts(rows, bout_gap=15)
    assert counts["g::t27"] == collections.Counter({22: 1})
    assert detail["g::t27"]["accepted_bouts"] == 1


def test_conflicting_reads_inside_bout_cast_no_vote():
    rows = [
        {"tracklet_key": "g::t2", "frame_idx": 100, "raw": "02"},
        {"tracklet_key": "g::t2", "frame_idx": 101, "raw": "22"},
    ]
    counts, detail = aggregate_digit_bouts(rows, bout_gap=15)
    assert counts == {}
    assert detail["g::t2"]["conflicting_bouts"] == 1


def _strong_vote(frame: int, raw: str = "22", **updates) -> dict:
    row = {
        "tracklet_key": "g::t27",
        "frame_idx": frame,
        "raw": raw,
        "subject_safe": True,
        "height": 200.0,
        "back_score": 80.0,
    }
    row.update(updates)
    return row


def test_strong_number_lock_uses_temporal_strata_without_reentry():
    rows = [_strong_vote(frame) for frame in range(100, 124, 2)]
    locks, detail = lock_strong_numbers(rows, {"g::t27": [22]})
    assert locks == {"g::t27": 22}
    assert detail["g::t27"]["quality_eligible_full_reads"] == 12
    assert detail["g::t27"]["frame_span"] == 22
    assert len(detail["g::t27"]["temporal_buckets"]) >= 2
    assert detail["g::t27"]["confidence_kind"].endswith("not_named_gold_calibration")


def test_strong_number_lock_fails_closed_on_one_conflicting_full_read():
    rows = [_strong_vote(frame) for frame in range(100, 124, 2)]
    rows.append(_strong_vote(126, raw="21"))
    locks, detail = lock_strong_numbers(rows, {"g::t27": [21, 22]})
    assert locks == {}
    assert "conflicting_full_number" in detail["g::t27"]["reasons"]


def test_strong_number_lock_rejects_correlated_or_quality_unknown_reads():
    same_stratum = [_strong_vote(frame) for frame in range(100, 107)]
    locks, detail = lock_strong_numbers(
        same_stratum,
        {"g::t27": [22]},
        policy={"min_consensus_lower_bound": 0.0},
    )
    assert locks == {}
    assert "insufficient_frame_span" in detail["g::t27"]["reasons"]
    missing_quality = [
        {"tracklet_key": "g::t27", "frame_idx": frame, "raw": "22", "subject_safe": True}
        for frame in range(100, 124, 2)
    ]
    locks, detail = lock_strong_numbers(missing_quality, {"g::t27": [22]})
    assert locks == {}
    assert detail["g::t27"]["rejected_rows"] == {"quality_unavailable": 12}


def test_enrich_subject_safe_votes_joins_quality_without_review_labels():
    votes = [{"tracklet_key": "g::t1", "frame_idx": 5, "raw": "22"}]
    safe = [{
        "tracklet_key": "g::t1", "frame_idx": 5, "crop": "crops/x.jpg",
        "subject_safe": True, "max_neighbor_overlap": 0.0,
    }]
    orientation = [{"tracklet_key": "g::t1", "frame_idx": 5, "back_score": 80, "height": 200}]
    assert enrich_subject_safe_votes(votes, safe, orientation) == [{
        "tracklet_key": "g::t1", "frame_idx": 5, "raw": "22",
        "crop": "crops/x.jpg", "subject_safe": True, "max_neighbor_overlap": 0.0,
        "back_score": 80.0, "height": 200.0,
        "quality_provenance": "pose_back_score_v1+subject_overlap_v1",
    }]


def test_auto_lock_requires_subject_safe_vote_rows():
    tracklets = [
        {"tracklet_id": 1, "frame_idx": frame, "cls": "player"}
        for frame in range(3)
    ]
    teams = [{"tracklet_id": 1, "team": "A"} for _ in range(3)]
    legacy_votes = [
        {"tracklet_key": "g::t1", "frame_idx": 0, "raw": "22"},
        {"tracklet_key": "g::t1", "frame_idx": 30, "raw": "22"},
    ]
    unsafe = build_safe_assignments(
        tracklets, legacy_votes, teams, "g", [22], team_rosters={"A": [22]},
    )
    assert unsafe["assignments"] == {}
    safe_votes = [{**row, "subject_safe": True} for row in legacy_votes]
    safe = build_safe_assignments(
        tracklets, safe_votes, teams, "g", [22], team_rosters={"A": [22]},
    )
    assert safe["assignments"][1]["jersey_number"] == 22


def test_review_override_vetoes_referee_and_keeps_only_manual_lock():
    tracklets = [
        {"tracklet_id": tid, "frame_idx": frame, "cls": "player"}
        for tid in (17, 27) for frame in range(3)
    ]
    votes = [
        {"tracklet_key": "g::t17", "frame_idx": 0, "raw": "21"},
        {"tracklet_key": "g::t17", "frame_idx": 30, "raw": "21"},
        {"tracklet_key": "g::t27", "frame_idx": 0, "raw": "22"},
    ]
    teams = [
        {"tracklet_id": tid, "team": "A"} for tid in (17, 27) for _ in range(3)
    ]
    core = build_safe_assignments(
        tracklet_rows=tracklets,
        vote_rows=votes,
        team_rows=teams,
        game="g",
        roster=[21, 22],
        team_rosters={"A": [21, 22]},
        overrides={
            "unreviewed_policy": "pending",
            "tracklets": {
                "17": {"action": "veto", "role": "referee"},
                "27": {"action": "manual_lock", "role": "player",
                       "team": "A", "jersey_number": 22},
            },
            "allow_overlap_merges": [],
        },
    )
    assert set(core["assignments"]) == {27}
    assert core["assignments"][27]["jersey_number"] == 22
    assert 17 in core["pending"]


# ------------------------------------------------------------------ frame selection


def test_select_top_k_frames_positive_scores_only():
    score_rows = [
        {"tracklet_key": "g::t1", "frame_idx": i, "back_score": s}
        for i, s in enumerate([10.0, 0.0, -3.0, 5.0, 7.0])
    ]
    assert select_top_k_frames(score_rows, k=3) == {"g::t1": [0, 3, 4]}
    assert select_top_k_frames(score_rows, k=1) == {"g::t1": [0]}


def test_crop_subject_safety_detects_entangled_neighbor():
    target = {"tracklet_id": 2, "cls": "player", "x1": 0, "y1": 0, "x2": 100, "y2": 200}
    separate = {"tracklet_id": 3, "cls": "player", "x1": 120, "y1": 0, "x2": 220, "y2": 200}
    entangled = {"tracklet_id": 4, "cls": "player", "x1": 50, "y1": 0, "x2": 150, "y2": 200}
    assert max_neighbor_overlap(target, [target, separate]) == 0.0
    assert max_neighbor_overlap(target, [target, entangled]) == 0.5


def test_load_spans_min_max():
    spans = load_spans([
        {"tracklet_id": 1, "frame_idx": 5},
        {"tracklet_id": 1, "frame_idx": 2},
        {"tracklet_id": 1, "frame_idx": 9},
    ])
    assert spans == {1: [2, 9]}
