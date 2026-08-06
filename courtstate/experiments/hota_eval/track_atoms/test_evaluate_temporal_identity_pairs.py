from __future__ import annotations

import json
from pathlib import Path

import courtstate.experiments.hota_eval.track_atoms.evaluate_temporal_identity_pairs as etp


def test_locked_number_requires_min_votes_and_unique_top() -> None:
    assert etp._locked_number([25, 25, 20], 3) is None  # 2 < 3
    assert etp._locked_number([25, 25, 25, 20], 3) == 25
    assert etp._locked_number([25, 25, 20, 20], 2) is None  # tie
    assert etp._locked_number([-1, -1, 7, 7, 7], 3) == 7  # -1 ignored
    assert etp._locked_number([-1, -1], 1) is None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_roster_side_numbers_gates_and_locks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(etp, "TEMPORAL_DIR", tmp_path)
    game = "testX"
    # open-set reads: crop a.jpg read by flash, b.jpg abstained by both, c.jpg read by 46v
    _write_jsonl(tmp_path / game / "jersey" / "votes-flash.jsonl", [
        {"crop": "crops/a.jpg", "tracklet_key": f"{game}::p::left", "number": 25},
        {"crop": "crops/b.jpg", "tracklet_key": f"{game}::p::left", "number": -1},
    ])
    _write_jsonl(tmp_path / game / "jersey-v2" / "votes-46v.jsonl", [
        {"crop": "crops/c.jpg", "tracklet_key": f"{game}::p::left", "number": 25},
    ])
    # roster votes: a/b/c all read 25, plus d.jpg (no open read) read 20
    _write_jsonl(tmp_path / game / "jersey-roster-exp" / "votes-roster-flash.jsonl", [
        {"crop": "../jersey/crops/a.jpg", "tracklet_key": f"{game}::p::left", "number": 25},
        {"crop": "../jersey/crops/b.jpg", "tracklet_key": f"{game}::p::left", "number": 25},
        {"crop": "../jersey-v2/crops/c.jpg", "tracklet_key": f"{game}::p::left", "number": 25},
        {"crop": "../jersey/crops/d.jpg", "tracklet_key": f"{game}::p::left", "number": 20},
    ])
    out = etp.load_roster_side_numbers(game, min_votes=2)
    # b gated out (both open models abstained), d gated out (no open read);
    # left locks 25 on a+c; right never appears -> None
    assert out[f"{game}::p"] == {"left": 25, "right": None}


def test_load_roster_side_numbers_missing_experiment_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(etp, "TEMPORAL_DIR", tmp_path)
    assert etp.load_roster_side_numbers("nope") == {}
