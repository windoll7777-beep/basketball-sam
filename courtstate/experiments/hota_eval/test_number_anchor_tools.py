from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from courtstate.experiments.hota_eval.box_gt.synth_mot_gt import load_corrections, replay, run
from courtstate.experiments.hota_eval.cross_validate import choose_number
from courtstate.experiments.hota_eval.read_jersey_numbers import (
    DIGITS_PROMPT,
    PROMPT,
    build_digits_prompt,
    build_prompt,
    parse_number,
)


def test_parse_number_requires_strict_number_only_response() -> None:
    assert parse_number("22") == 22
    assert parse_number(" 0\n") == 0
    assert parse_number("99") == 99
    assert parse_number("号码是22") == -1
    assert parse_number("22 or 23") == -1
    assert parse_number("100") == -1
    assert parse_number("-1") == -1


def test_build_prompt_open_set_is_default_constant() -> None:
    assert build_prompt() is PROMPT
    assert build_prompt([]) is PROMPT


def test_build_prompt_roster_lists_sorted_candidates() -> None:
    prompt = build_prompt([25, 5, 20, 7])
    assert prompt is not PROMPT
    assert "5、7、20、25" in prompt
    assert "名单" in prompt
    assert "-1" in prompt


def test_build_digits_prompt_keeps_roster_constraints() -> None:
    assert build_digits_prompt() is DIGITS_PROMPT
    prompt = build_digits_prompt([25, 5, 20, 7])
    assert prompt is not DIGITS_PROMPT
    assert "5、7、20、25" in prompt
    assert "严禁用名单补猜" in prompt
    assert "画面里有多个人" in prompt


def test_parse_digits_two_char_contract() -> None:
    from courtstate.experiments.hota_eval.read_jersey_numbers import parse_digits

    assert parse_digits("25") == (2, 5)
    assert parse_digits("2-") == (2, None)
    assert parse_digits("-5") == (None, 5)
    assert parse_digits("--") == (None, None)
    assert parse_digits(" 25 \n") == (2, 5)
    assert parse_digits("2－") == (2, None)  # full-width dash placeholder tolerated
    assert parse_digits("-1") == (None, None)  # legacy abstain habit, NOT ones=1


def test_parse_digits_fallbacks_and_garbage() -> None:
    from courtstate.experiments.hota_eval.read_jersey_numbers import parse_digits

    assert parse_digits("7") == (None, 7)  # single digit fallback
    assert parse_digits("44") == (4, 4)
    assert parse_digits("看不到") is None
    assert parse_digits("") is None
    assert parse_digits("255") is None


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


def test_box_gt_exports_attrs_and_explicit_review_coverage(tmp_path: Path) -> None:
    prefill = tmp_path / "prefill.json"
    manifest = tmp_path / "manifest.json"
    corrections = tmp_path / "corrections.jsonl"
    output = tmp_path / "out"
    prefill.write_text(json.dumps([
        {"frame_idx": 10, "box_key": "p:10:0", "gid": 7,
         "x1": 0, "y1": 0, "x2": 10, "y2": 20},
    ]))
    manifest.write_text(json.dumps({"windows": [{"start": 10, "end": 11}]}))
    corrections.write_text("\n".join([
        json.dumps({
            "frame_idx": 10, "op": "attrs", "box_key": "p:10:0", "gid": 7,
            "attrs": {"team": "A", "role": "player", "visibility": "partial",
                      "occlusion": "heavy", "ghost": False, "duplicate": False},
        }),
        json.dumps({
            "frame_idx": 11, "op": "add", "box_key": "a:11:0", "gid": 8,
            "box": [1, 0, 11, 20],
            "attrs": {"team": "B", "role": "player", "visibility": "full",
                      "occlusion": "none", "ghost": False, "duplicate": False},
        }),
        json.dumps({"frame_idx": 10, "op": "frame_status", "status": "reviewed"}),
    ]) + "\n")

    assert run(prefill, corrections, output, manifest) == {"w1": 2}
    rows = [json.loads(line) for line in (output / "reviewed_boxes.jsonl").read_text().splitlines()]
    assert rows[0]["attrs"]["occlusion"] == "heavy"
    assert rows[0]["reviewed"] is True
    assert rows[1]["reviewed"] is False
    assert json.loads((output / "review_summary.json").read_text()) == {
        "boxes": 2,
        "frames_reviewed": 1,
        "frames_total": 2,
        "frames_unreviewed": 1,
        "uncertain_gid_boxes": 0,
        "correction_events": 3,
        "delete_events": 0,
        "deletions_by_reason": {},
    }


def test_box_gt_rejects_invalid_attrs_on_add(tmp_path: Path) -> None:
    corrections = tmp_path / "corrections.jsonl"
    corrections.write_text(json.dumps({
        "frame_idx": 10,
        "op": "add",
        "box_key": "a:10:0",
        "gid": 8,
        "box": [1, 2, 3, 4],
        "attrs": {"occlusion": "probably"},
    }) + "\n")
    with pytest.raises(RuntimeError, match="invalid occlusion"):
        load_corrections(corrections)


def test_box_gt_rejects_invalid_delete_reason(tmp_path: Path) -> None:
    corrections = tmp_path / "corrections.jsonl"
    corrections.write_text(json.dumps({
        "frame_idx": 10,
        "op": "delete",
        "box_key": "p:10:0",
        "gid": 8,
        "reason": "maybe",
    }) + "\n")
    with pytest.raises(RuntimeError, match="invalid delete reason"):
        load_corrections(corrections)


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
