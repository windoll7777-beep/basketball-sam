"""Tests for build_temporal_pairs_ledger."""

from __future__ import annotations

import json

from courtstate.experiments.hota_eval.track_atoms.build_temporal_pairs_ledger import (
    build_game_ledger,
    load_observations,
    load_review_bindings,
    split_side,
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_game(tmp_path):
    game_dir = tmp_path / "gold-cba-testX"
    _write_jsonl(game_dir / "review-packages" / "review-zone-adjacent-v1" / "private_manifest.jsonl", [
        {"review_id": "atom-aaa", "tracklet_key": "0:7", "event_kind": "contiguous_boundary",
         "left_anchor": 100, "right_anchor": 101},
        {"review_id": "atom-bbb", "tracklet_key": "integrity-root-x", "event_kind": "gap_boundary",
         "left_anchor": 50, "right_anchor": 60},
    ])
    _write_jsonl(game_dir / "production-tracklets.jsonl", [
        {"shot_id": 0, "tracklet_id": 7, "frame_idx": f, "x1": 0, "y1": 0, "x2": 10, "y2": 10}
        for f in range(90, 111)
    ])
    _write_jsonl(game_dir / "components-gold-v1" / "component_tracklets.jsonl", [
        {"frame_idx": f, "x1": 0, "y1": 0, "x2": 10, "y2": 10,
         "source_root_track_atom_id": "integrity-root-x", "source_leaf_track_atom_id": "purity-segment-y"}
        for f in list(range(40, 51)) + list(range(60, 71))
    ])
    _write_jsonl(game_dir / "gold-labels-v1" / "gold_labels.jsonl", [
        {"review_id": "atom-aaa", "family": "zone-adjacent", "final_label": "different_identity",
         "gold_eligible": True},
        {"review_id": "atom-bbb", "family": "lineage-followup", "final_label": "same_identity",
         "gold_eligible": True},
        {"review_id": "atom-ccc", "family": "zone-adjacent", "final_label": "uncertain",
         "gold_eligible": False},
        {"review_id": "atom-ddd", "family": "zone-adjacent", "final_label": "same_identity",
         "gold_eligible": True},
    ])
    return game_dir


def test_load_review_bindings(tmp_path):
    game_dir = _make_game(tmp_path)
    bindings = load_review_bindings(game_dir)
    assert bindings["atom-aaa"]["tracklet_key"] == "0:7"
    assert bindings["atom-bbb"]["event_kind"] == "gap_boundary"


def test_load_observations_keys(tmp_path):
    game_dir = _make_game(tmp_path)
    obs = load_observations(game_dir)
    assert len(obs["0:7"]) == 21
    assert len(obs["integrity-root-x"]) == 22


def test_split_side_contiguous():
    frames = [{"frame_idx": f} for f in range(90, 111)]
    left = split_side(frames, "left", 100, 101)
    right = split_side(frames, "right", 100, 101)
    assert left[-1]["frame_idx"] == 100
    assert right[0]["frame_idx"] == 101


def test_build_game_ledger(tmp_path):
    game_dir = _make_game(tmp_path)
    ledger, unresolved = build_game_ledger(game_dir, "testX")
    assert len(ledger) == 2
    by_id = {r["review_id"]: r for r in ledger}
    assert by_id["atom-aaa"]["label"] == "different_identity"
    assert by_id["atom-aaa"]["left"]["last_frame"] == 100
    assert by_id["atom-aaa"]["right"]["first_frame"] == 101
    assert by_id["atom-bbb"]["left"]["observation_count"] == 11
    assert by_id["atom-bbb"]["right"]["observation_count"] == 11
    # atom-ddd has no package binding
    assert len(unresolved) == 1
    assert unresolved[0]["review_id"] == "atom-ddd"
