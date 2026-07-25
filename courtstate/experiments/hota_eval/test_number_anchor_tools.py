from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from courtstate.experiments.hota_eval.box_gt.synth_mot_gt import replay
from courtstate.experiments.hota_eval.cross_validate import choose_number
from courtstate.experiments.hota_eval.read_jersey_numbers import parse_number


def test_parse_number_requires_strict_number_only_response() -> None:
    assert parse_number("22") == 22
    assert parse_number(" 0\n") == 0
    assert parse_number("99") == 99
    assert parse_number("号码是22") == -1
    assert parse_number("22 or 23") == -1
    assert parse_number("100") == -1
    assert parse_number("-1") == -1


def test_choose_number_requires_unique_cross_reader_winner() -> None:
    assert choose_number([22, 22, -1], [22, -1]) == 22
    assert choose_number([22, 22], [-1, -1]) is None
    assert choose_number([22, 23], [22, 23]) is None


def test_box_gt_replay_targets_one_duplicate_gid_by_box_key() -> None:
    prefill = {
        10: [
            {"box_key": "p:10:0", "gid": 7, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"box_key": "p:10:1", "gid": 7, "x1": 20, "y1": 20, "x2": 30, "y2": 30},
        ]
    }
    corrected = replay(
        prefill,
        [{"frame_idx": 10, "op": "delete", "box_key": "p:10:1", "gid": 7}],
    )
    assert [box["box_key"] for box in corrected[10]] == ["p:10:0"]


def test_box_gt_replay_skips_ambiguous_legacy_gid(capsys) -> None:
    prefill = {
        10: [
            {"box_key": "p:10:0", "gid": 7, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"box_key": "p:10:1", "gid": 7, "x1": 20, "y1": 20, "x2": 30, "y2": 30},
        ]
    }
    corrected = replay(prefill, [{"frame_idx": 10, "op": "delete", "gid": 7}])
    assert len(corrected[10]) == 2
    assert "ambiguous legacy target" in capsys.readouterr().err


def test_constraint_checker_fails_closed_on_team_conflict(tmp_path: Path) -> None:
    identities = tmp_path / "identities.json"
    tracks = tmp_path / "tracks.jsonl"
    identities.write_text(
        json.dumps([
            {"gid": 1, "team": "A", "number": None, "members": ["0:1", "0:2"]}
        ]),
        encoding="utf-8",
    )
    tracks.write_text(
        "\n".join([
            json.dumps({"tracklet_key": "0:1", "team_id": "A", "start_frame": 0, "end_frame": 9}),
            json.dumps({"tracklet_key": "0:2", "team_id": "B", "start_frame": 10, "end_frame": 19}),
        ]) + "\n",
        encoding="utf-8",
    )
    script = Path(__file__).with_name("check_constraints.py")
    result = subprocess.run(
        [sys.executable, str(script), "--identities", str(identities),
         "--tracks-global", str(tracks)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert any(row["kind"] == "V4_team_inconsistent" for row in report["details"])
