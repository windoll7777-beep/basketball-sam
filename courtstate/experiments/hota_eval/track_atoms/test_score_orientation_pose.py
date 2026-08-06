from __future__ import annotations

from courtstate.experiments.hota_eval.track_atoms.score_orientation_pose import back_score


def _conf(nose=0.0, shoulder_l=0.9, shoulder_r=0.9):
    c = [0.0] * 17
    c[0] = nose
    c[5], c[6] = shoulder_l, shoulder_r
    return c


def test_back_score_high_when_shoulders_visible_face_hidden() -> None:
    assert back_score(_conf(nose=0.0), 200) > 150


def test_back_score_much_lower_when_face_visible() -> None:
    front = back_score(_conf(nose=0.9), 200)
    back = back_score(_conf(nose=0.0), 200)
    assert front < back * 0.2


def test_back_score_zero_when_shoulders_occluded() -> None:
    assert back_score(_conf(nose=0.0, shoulder_l=0.1), 200) == 0.0


def test_back_score_none_keypoints() -> None:
    assert back_score(None, 200) == 0.0
