"""Synthetic contract tests for the R9 multi-game dataset manifest."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from detect_shots import merge_adjacent
from freeze_reid_validation_manifest import (
    apply_cut_review,
    decoded_frame_count,
    parse_rate,
    selected_live_shots,
    validate_policy,
    validate_shots,
)


def t_frame_rate_preserves_50fps() -> None:
    assert parse_rate("50/1") == 50.0
    assert abs(parse_rate("1276/51") - 25.0196078431) < 1e-9


def t_decoded_frame_count_overrides_container_header() -> None:
    assert decoded_frame_count({"nb_frames": "957", "nb_read_frames": "913"}) == 913
    assert decoded_frame_count({"nb_frames": "500", "nb_read_frames": "N/A"}) == 500


def t_merge_adjacent_uses_original_lengths() -> None:
    shots = [
        {"shot_id": 0, "start_frame": 0, "end_frame": 9, "kind": "live", "player_mean": 10.0},
        {"shot_id": 1, "start_frame": 10, "end_frame": 39, "kind": "live", "player_mean": 6.0},
    ]
    merged = merge_adjacent(shots)
    assert len(merged) == 1
    assert merged[0]["start_frame"] == 0 and merged[0]["end_frame"] == 39
    assert merged[0]["player_mean"] == 7.0


def t_shots_must_cover_every_frame() -> None:
    shots = [
        {"shot_id": 0, "start_frame": 0, "end_frame": 24, "kind": "nonlive"},
        {"shot_id": 1, "start_frame": 25, "end_frame": 99, "kind": "live"},
    ]
    validate_shots(shots, 100)
    broken = [dict(shots[0]), dict(shots[1], start_frame=26)]
    try:
        validate_shots(broken, 100)
    except ValueError as error:
        assert "gap or overlap" in str(error)
    else:
        raise AssertionError("shot gap was accepted")


def t_only_live_shots_can_be_selected() -> None:
    shots = [
        {"shot_id": 0, "start_frame": 0, "end_frame": 24, "kind": "nonlive", "player_mean": 1.0},
        {"shot_id": 1, "start_frame": 25, "end_frame": 488, "kind": "live", "player_mean": 10.0},
    ]
    selected = selected_live_shots(shots, [1])
    assert selected[0]["frame_count"] == 464
    try:
        selected_live_shots(shots, [0])
    except ValueError as error:
        assert "not live" in str(error)
    else:
        raise AssertionError("nonlive shot was selected")


def t_cut_review_requires_every_boundary_and_merges_only_explicit_false_positive() -> None:
    shots = [
        {"shot_id": 0, "start_frame": 0, "end_frame": 536, "kind": "live", "player_mean": 9.46},
        {"shot_id": 1, "start_frame": 537, "end_frame": 912, "kind": "live", "player_mean": 9.18},
    ]
    reviewed = apply_cut_review(
        shots,
        [{"boundary_frame": 537, "decision": "merge_false_positive"}],
    )
    assert reviewed == [
        {"shot_id": 0, "start_frame": 0, "end_frame": 912, "kind": "live", "player_mean": 9.34}
    ]
    try:
        apply_cut_review(shots, [])
    except ValueError as error:
        assert "boundaries" in str(error)
    else:
        raise AssertionError("incomplete cut review was accepted")


def t_policy_requires_three_games_and_one_long_shot() -> None:
    games = [
        {
            "game_id": "a",
            "role": "regression",
            "minimum_live_frames": 400,
            "selected_live_frames": 464,
            "selected_live_shots": [{"frame_count": 464}],
        },
        {
            "game_id": "b",
            "role": "promotion",
            "minimum_live_frames": 300,
            "selected_live_frames": 310,
            "selected_live_shots": [{"frame_count": 310}],
        },
        {
            "game_id": "c",
            "role": "promotion",
            "minimum_live_frames": 300,
            "selected_live_frames": 300,
            "selected_live_shots": [{"frame_count": 150}, {"frame_count": 150}],
        },
    ]
    policy = {
        "min_games": 3,
        "min_promotion_games": 2,
        "min_total_live_frames": 1000,
        "min_continuous_live_frames": 400,
    }
    summary = validate_policy(games, policy)
    assert summary["selected_live_frames"] == 1074
    assert summary["longest_continuous_live_frames"] == 464


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        test()
        print(f"[OK] {test.__name__}", flush=True)
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
