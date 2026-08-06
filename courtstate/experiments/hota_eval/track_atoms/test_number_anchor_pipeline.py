"""Pure-logic tests for number_anchor_pipeline: lock, exclusion, attach, render.

No pose model, no LR training, no API calls — the heavy stages are covered by
the test9 end-to-end validation run, not here.
"""

from __future__ import annotations

import collections

from number_anchor_pipeline import (
    assign_identities,
    attach_to_anchors,
    build_render_rows,
    full_read_vote_counts,
    load_spans,
    load_teams,
    lock_numbers,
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
        "g::t3": collections.Counter({20: 3, 24: 1}),  # clear winner -> lock
    }
    locks, _ = lock_numbers(counts)
    assert locks == {"g::t3": 20}


def test_lock_min_votes_configurable():
    counts = {"g::t1": collections.Counter({9: 3})}
    assert lock_numbers(counts, min_votes=4)[0] == {}
    assert lock_numbers(counts, min_votes=3)[0] == {"g::t1": 9}


# ------------------------------------------------------------------ mutual exclusion


SPANS = {1: [0, 35], 2: [0, 100], 14: [80, 155], 19: [124, 258], 22: [188, 261]}


def test_same_team_same_number_nonoverlap_is_one_identity():
    locks = {"g::t1": 20, "g::t19": 20}
    identities = assign_identities(locks, {1: "B", 19: "B"}, SPANS)
    assert list(identities) == ["B#20"]
    assert identities["B#20"]["tracklets"] == [1, 19]
    assert identities["B#20"]["span_overlap"] is False


def test_same_team_same_number_overlap_merges_as_double_box():
    locks = {"g::t2": 14, "g::t14": 14}
    identities = assign_identities(locks, {2: "A", 14: "A"}, SPANS)
    assert list(identities) == ["A#14"]
    assert identities["A#14"]["span_overlap"] is True
    assert identities["A#14"]["overlap_interpretation"] == "double_box_same_player"


def test_different_teams_same_number_are_independent():
    locks = {"g::t2": 14, "g::t14": 14}
    identities = assign_identities(locks, {2: "A", 14: "B"}, SPANS)
    assert set(identities) == {"A#14", "B#14"}
    assert identities["A#14"]["tracklets"] == [2]
    assert identities["B#14"]["tracklets"] == [14]


def test_missing_team_file_falls_back_to_single_group():
    locks = {"g::t2": 14, "g::t14": 14}
    identities = assign_identities(locks, {}, SPANS)  # no team labels at all
    assert list(identities) == ["U#14"]
    assert identities["U#14"]["tracklets"] == [2, 14]


def test_load_teams_majority_and_blank_rows_ignored():
    rows = [
        {"tracklet_id": 1, "team": "A"}, {"tracklet_id": 1, "team": "A"},
        {"tracklet_id": 1, "team": "B"}, {"tracklet_id": 2, "team": ""},
    ]
    assert load_teams(rows) == {1: "A"}
    assert load_teams(None) == {}


def test_spans_overlap_boundaries():
    assert spans_overlap([0, 10], [10, 20]) is True
    assert spans_overlap([0, 9], [10, 20]) is False


# ------------------------------------------------------------------ attach rule


def test_attach_picks_nearest_anchor_below_threshold():
    scores = {(5, 2): 0.4, (5, 22): -0.9, (5, 9): 1.5}
    anchors = {2: "A#14", 22: "A#14", 9: "A#77"}
    attachments, pending = attach_to_anchors([5], anchors, lambda a, b: scores[(a, b)], -0.62)
    assert attachments[5] == {"identity": "A#14", "anchor_tracklet": 22, "score": -0.9}
    assert pending == []


def test_attach_above_threshold_stays_pending():
    anchors = {2: "A#14"}
    attachments, pending = attach_to_anchors([5], anchors, lambda a, b: -0.1, -0.62)
    assert attachments == {}
    assert pending == [5]


def test_attach_missing_score_stays_pending():
    anchors = {2: "A#14"}
    attachments, pending = attach_to_anchors([5], anchors, lambda a, b: None, -0.62)
    assert attachments == {}
    assert pending == [5]


# ------------------------------------------------------------------ render rows


def test_render_rows_assign_number_or_grey_pending():
    rows = [
        {"tracklet_id": 2, "frame_idx": 0, "obj_id": 2, "x1": 0, "y1": 0, "x2": 1, "y2": 1},
        {"tracklet_id": 7, "frame_idx": 0, "obj_id": 7, "x1": 0, "y1": 0, "x2": 1, "y2": 1},
    ]
    out = build_render_rows(rows, {2: 14})
    assert out[0]["obj_id"] == 14 and out[0]["team"] == ""
    assert out[1]["obj_id"] == 7 and out[1]["team"] == "U"


# ------------------------------------------------------------------ frame selection


def test_select_top_k_frames_positive_scores_only():
    score_rows = [
        {"tracklet_key": "g::t1", "frame_idx": i, "back_score": s}
        for i, s in enumerate([10.0, 0.0, -3.0, 5.0, 7.0])
    ]
    assert select_top_k_frames(score_rows, k=3) == {"g::t1": [0, 3, 4]}
    assert select_top_k_frames(score_rows, k=1) == {"g::t1": [0]}


def test_load_spans_min_max():
    spans = load_spans([
        {"tracklet_id": 1, "frame_idx": 5},
        {"tracklet_id": 1, "frame_idx": 2},
        {"tracklet_id": 1, "frame_idx": 9},
    ])
    assert spans == {1: [2, 9]}
