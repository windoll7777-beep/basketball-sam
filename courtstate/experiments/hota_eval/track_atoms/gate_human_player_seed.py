"""Fail-closed human/player seed gate for anonymous identity pooling."""

from __future__ import annotations

from dataclasses import dataclass


BBox = tuple[float, float, float, float]

NON_PLAYER_DETECTOR_CLASSES = frozenset(
    {"advertisement", "backboard", "ball", "basket", "billboard", "board", "hoop", "rim"}
)
NON_PLAYER_COURT_ZONES = frozenset({"advertisement", "boards", "hoop_structure"})


@dataclass(frozen=True)
class HumanSeedEvidence:
    instance_id: str
    detector_class: str | None
    detector_score: float | None
    pose_keypoint_count: int | None
    pose_containment_fraction: float | None
    bbox: BBox | None
    court_zone: str | None = None
    role_reject: bool | None = None


@dataclass(frozen=True)
class HumanSeedDecision:
    instance_id: str
    status: str
    reason: str
    eligible_for_assignment: bool
    advisory_only: bool = True


def _normalized_label(value: str | None) -> str | None:
    if value is None:
        return None
    label = value.strip().lower()
    return label or None


def _pose_absent(evidence: HumanSeedEvidence) -> bool:
    count = evidence.pose_keypoint_count
    fraction = evidence.pose_containment_fraction
    return (count is None or count == 0) and (fraction is None or fraction <= 0)


def gate_human_player_seed(
    evidence: HumanSeedEvidence,
    *,
    minimum_pose_keypoints: int = 4,
    minimum_containment: float = 0.35,
) -> HumanSeedDecision:
    """Admit only player-like seeds; hoop/board/role rejects stay out of the pool."""
    if minimum_pose_keypoints < 1 or not 0 < minimum_containment <= 1:
        raise ValueError("invalid human seed thresholds")
    if not evidence.instance_id:
        raise ValueError("instance_id is required")

    detector = _normalized_label(evidence.detector_class)
    zone = _normalized_label(evidence.court_zone)
    if evidence.role_reject is True:
        return HumanSeedDecision(evidence.instance_id, "non_player_or_unavailable", "role_reject", False)
    if detector in NON_PLAYER_DETECTOR_CLASSES:
        return HumanSeedDecision(
            evidence.instance_id, "non_player_or_unavailable", "non_player_detector", False
        )
    if zone in NON_PLAYER_COURT_ZONES and _pose_absent(evidence):
        return HumanSeedDecision(
            evidence.instance_id, "non_player_or_unavailable", "court_zone_rejected", False
        )
    if evidence.pose_keypoint_count == 0 and detector != "player":
        return HumanSeedDecision(
            evidence.instance_id,
            "non_player_or_unavailable",
            "empty_pose_without_player_detector",
            False,
        )

    pose_support = (
        evidence.pose_keypoint_count is not None
        and evidence.pose_keypoint_count >= minimum_pose_keypoints
    ) or (
        evidence.pose_containment_fraction is not None
        and evidence.pose_containment_fraction >= minimum_containment
    )
    if detector == "player":
        # A missing pose is not negative evidence; only an explicit non-person cue rejects.
        return HumanSeedDecision(evidence.instance_id, "player_candidate", "player_detector", True)
    if pose_support:
        return HumanSeedDecision(
            evidence.instance_id, "player_candidate", "pose_person_containment", True
        )
    return HumanSeedDecision(
        evidence.instance_id, "unknown", "insufficient_human_evidence", False
    )
