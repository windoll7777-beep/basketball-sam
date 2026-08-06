from __future__ import annotations

from courtstate.experiments.hota_eval.track_atoms.crop_fullspan_jersey_crops import (
    pick_readable_frames,
)


def _obs(frame_idx: int, height: int, score: float = 0.9) -> dict:
    return {"frame_idx": frame_idx, "x1": 0, "y1": 0, "x2": 10, "y2": height, "score": score}


def test_pick_readable_frames_prefers_tallest_box_per_bucket() -> None:
    obs = [_obs(0, 100), _obs(1, 200), _obs(2, 150)]  # one bucket when per_side=1
    picked = pick_readable_frames(obs, per_side=1)
    assert len(picked) == 1 and picked[0]["frame_idx"] == 1


def test_pick_readable_frames_spreads_across_time() -> None:
    obs = [_obs(f, 100) for f in range(100)]
    # the tall frames cluster early; buckets must still cover the whole span
    obs[5] = _obs(5, 300)
    obs[95] = _obs(95, 250)
    picked = pick_readable_frames(obs, per_side=4)
    frames = [o["frame_idx"] for o in picked]
    assert frames[0] == 5 and frames[-1] == 95
    assert len(picked) == 4


def test_pick_readable_frames_empty_and_short() -> None:
    assert pick_readable_frames([], 8) == []
    obs = [_obs(10, 120), _obs(11, 90)]
    assert len(pick_readable_frames(obs, 8)) >= 1


def test_pick_readable_frames_prefers_orientation_score_over_height() -> None:
    # same bucket: short-but-back-facing should beat tall-but-side-view
    obs = [_obs(0, 300), _obs(1, 100)]
    scores = {0: 5.0, 1: 180.0}
    picked = pick_readable_frames(obs, per_side=1, scores=scores)
    assert picked[0]["frame_idx"] == 1
    # without scores, height wins as before
    assert pick_readable_frames(obs, per_side=1)[0]["frame_idx"] == 0
