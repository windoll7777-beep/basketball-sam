from gate_human_player_seed import HumanSeedEvidence, gate_human_player_seed


def evidence(**overrides: object) -> HumanSeedEvidence:
    payload = {
        "instance_id": "seed",
        "detector_class": "player",
        "detector_score": 0.9,
        "pose_keypoint_count": 12,
        "pose_containment_fraction": 0.8,
        "bbox": (10.0, 20.0, 40.0, 120.0),
        "court_zone": "in_court",
        "role_reject": False,
    }
    payload.update(overrides)
    return HumanSeedEvidence(**payload)  # type: ignore[arg-type]


def test_player_detector_with_pose_is_eligible() -> None:
    decision = gate_human_player_seed(evidence())
    assert decision.status == "player_candidate"
    assert decision.eligible_for_assignment is True


def test_hoop_or_board_seed_is_rejected_even_if_box_is_stable() -> None:
    hoop = gate_human_player_seed(
        evidence(detector_class="hoop", pose_keypoint_count=0, pose_containment_fraction=0.0)
    )
    board = gate_human_player_seed(
        evidence(
            detector_class="billboard",
            court_zone="advertisement",
            pose_keypoint_count=None,
            pose_containment_fraction=None,
        )
    )
    assert hoop.status == "non_player_or_unavailable"
    assert board.status == "non_player_or_unavailable"
    assert hoop.eligible_for_assignment is False
    assert board.eligible_for_assignment is False


def test_missing_court_is_not_negative_evidence() -> None:
    decision = gate_human_player_seed(evidence(court_zone=None))
    assert decision.status == "player_candidate"
    assert decision.reason != "court_zone_rejected"


def test_role_reject_cannot_enter_identity_pool() -> None:
    decision = gate_human_player_seed(evidence(role_reject=True))
    assert decision.status == "non_player_or_unavailable"
    assert decision.eligible_for_assignment is False


def test_pose_miss_does_not_reject_a_player_detector() -> None:
    decision = gate_human_player_seed(
        evidence(pose_keypoint_count=None, pose_containment_fraction=None)
    )
    assert decision.status == "player_candidate"
    assert decision.eligible_for_assignment is True


def test_no_player_evidence_stays_unknown_and_ineligible() -> None:
    decision = gate_human_player_seed(
        evidence(
            detector_class=None,
            detector_score=None,
            pose_keypoint_count=None,
            pose_containment_fraction=None,
            court_zone=None,
            role_reject=None,
        )
    )
    assert decision.status == "unknown"
    assert decision.eligible_for_assignment is False
