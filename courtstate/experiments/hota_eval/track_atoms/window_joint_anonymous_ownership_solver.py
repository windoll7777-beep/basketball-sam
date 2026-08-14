"""Window-level one-to-one anonymous ownership with hysteresis and reject."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from detect_track_atom_boundaries import appearance_distance


BBox = tuple[float, float, float, float]
SEED_STATUSES = frozenset({"player_candidate", "non_player_or_unavailable", "unknown"})
INF = 1_000_000.0
REJECT_COST = 10.0


@dataclass(frozen=True)
class OwnershipInstance:
    instance_id: str
    bbox: BBox
    seed_status: str
    appearance: np.ndarray | None = None
    directional_mask_iou: float | None = None
    tracker_tracklet_id: int | None = None


@dataclass(frozen=True)
class OwnershipIdentity:
    identity_id: str
    previous_instance_id: str | None = None
    previous_bbox: BBox | None = None
    appearance_memory: np.ndarray | None = None
    cannot_link_instance_ids: tuple[str, ...] = ()
    challenger_instance_id: str | None = None
    challenger_streak: int = 0
    expected_tracker_tracklet_id: int | None = None


@dataclass(frozen=True)
class FrameOwnershipInput:
    frame_idx: int
    identities: tuple[OwnershipIdentity, ...]
    instances: tuple[OwnershipInstance, ...]


@dataclass(frozen=True)
class IdentityAssignment:
    identity_id: str
    instance_id: str | None
    status: str
    cost: float | None
    margin: float | None
    memory_update_allowed: bool
    identity_transfer: bool
    reason: str
    advisory_only: bool = True


@dataclass(frozen=True)
class FrameOwnershipResult:
    frame_idx: int
    assignments: tuple[IdentityAssignment, ...]
    collision_count: int
    non_player_assigned: int
    forced_assignment: int
    memory_updated_on_conflict: int
    coverage_assigned: int
    dormant_count: int
    false_human_seed_rejected: int
    tracker_consistency_conflicts: int
    hysteresis_blocked_switches: int
    advisory_only: bool = True
    identity_assignment_allowed: bool = False


@dataclass(frozen=True)
class WindowOwnershipReport:
    frames: tuple[FrameOwnershipResult, ...]
    identities: tuple[str, ...]
    assigned_decisions: int
    dormant_decisions: int
    pending_decisions: int
    collision_count: int
    non_player_assigned: int
    forced_assignment: int
    memory_updated_on_conflict: int
    hysteresis_blocked_switches: int
    tracker_consistency_conflicts: int
    false_human_seed_rejected: int
    physical_owner_review: None
    physical_identity_claimed: bool = False
    advisory_only: bool = True
    identity_assignment_allowed: bool = False
    production_promotion_allowed: bool = False
    test10_opened: bool = False


def _center(bbox: BBox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _height(bbox: BBox) -> float:
    return max(8.0, bbox[3] - bbox[1])


def _motion_cost(previous: BBox, current: BBox, frame_gap: int) -> float:
    scale = (_height(previous) + _height(current)) / 2.0
    dx, dy = _center(current)[0] - _center(previous)[0], _center(current)[1] - _center(previous)[1]
    return float(np.hypot(dx, dy) / scale / max(1, frame_gap))


def _validate_thresholds(
    maximum_motion_cost: float,
    maximum_appearance_distance: float,
    minimum_switch_margin: float,
    switch_confirm_frames: int,
) -> None:
    if maximum_motion_cost <= 0 or not 0 < maximum_appearance_distance <= 1:
        raise ValueError("invalid ownership cost thresholds")
    if minimum_switch_margin < 0 or switch_confirm_frames < 1:
        raise ValueError("invalid hysteresis thresholds")


def _validate_frame(frame: FrameOwnershipInput) -> None:
    if frame.frame_idx < 0:
        raise ValueError("frame_idx must be non-negative")
    identity_ids = [row.identity_id for row in frame.identities]
    instance_ids = [row.instance_id for row in frame.instances]
    if not identity_ids or any(not item for item in identity_ids):
        raise ValueError("identities must have unique non-empty ids")
    if len(identity_ids) != len(set(identity_ids)):
        raise ValueError("duplicate identity id")
    if any(not item for item in instance_ids) or len(instance_ids) != len(set(instance_ids)):
        raise ValueError("duplicate or empty instance id")
    if any(row.seed_status not in SEED_STATUSES for row in frame.instances):
        raise ValueError("invalid seed_status")


def _pair_cost(
    identity: OwnershipIdentity,
    instance: OwnershipInstance,
    *,
    frame_gap: int,
    maximum_motion_cost: float,
    maximum_appearance_distance: float,
    motion_weight: float,
    appearance_weight: float,
    sam_consistency_bonus: float,
    minimum_directional_iou: float,
    strict: bool,
) -> tuple[float, float | None, bool]:
    if instance.seed_status != "player_candidate" or instance.instance_id in identity.cannot_link_instance_ids:
        return INF, None, False
    motion = (
        _motion_cost(identity.previous_bbox, instance.bbox, frame_gap)
        if identity.previous_bbox is not None
        else None
    )
    motion_blocked = motion is not None and motion > maximum_motion_cost
    distance = appearance_distance(identity.appearance_memory, instance.appearance)
    appearance_conflict = distance is not None and distance >= maximum_appearance_distance
    if identity.previous_bbox is None and distance is None:
        return INF, distance, appearance_conflict
    if strict and (motion_blocked or appearance_conflict):
        return INF, distance, appearance_conflict
    cost = motion_weight * (0.0 if motion is None else motion)
    cost += appearance_weight * (0.0 if distance is None else distance)
    if (
        instance.directional_mask_iou is not None
        and instance.directional_mask_iou >= minimum_directional_iou
    ):
        cost -= sam_consistency_bonus
    return float(cost), distance, appearance_conflict


def _best_challenger(
    costs: dict[str, tuple[float, float | None, bool]],
    incumbent_id: str | None,
) -> tuple[str | None, float]:
    others = [
        (instance_id, payload[0])
        for instance_id, payload in costs.items()
        if instance_id != incumbent_id and payload[0] < REJECT_COST
    ]
    if not others:
        return None, INF
    instance_id, cost = min(others, key=lambda item: (item[1], item[0]))
    return instance_id, cost


def require_complete_window_decisions(
    report: WindowOwnershipReport,
    *,
    frame_start: int,
    frame_end: int,
    identity_ids: tuple[str, ...],
) -> None:
    """Refuse review video materialization when any frame/identity is missing."""
    expected_frames = list(range(frame_start, frame_end + 1))
    got_frames = [row.frame_idx for row in report.frames]
    if got_frames != expected_frames:
        raise ValueError("incomplete materialization window")
    expected_identities = tuple(sorted(identity_ids))
    for frame in report.frames:
        got_identities = tuple(sorted(row.identity_id for row in frame.assignments))
        if got_identities != expected_identities or len(frame.assignments) != len(expected_identities):
            raise ValueError(f"missing identity decision in frame {frame.frame_idx}")


def solve_window_joint_anonymous_ownership(
    frames: list[FrameOwnershipInput] | tuple[FrameOwnershipInput, ...],
    *,
    maximum_motion_cost: float = 1.25,
    maximum_appearance_distance: float = 0.45,
    minimum_switch_margin: float = 0.15,
    switch_confirm_frames: int = 3,
    motion_weight: float = 1.0,
    appearance_weight: float = 1.0,
    sam_consistency_bonus: float = 0.1,
    minimum_directional_iou: float = 0.65,
) -> WindowOwnershipReport:
    """Assign every identity in a window jointly; never force a full roster."""
    _validate_thresholds(
        maximum_motion_cost,
        maximum_appearance_distance,
        minimum_switch_margin,
        switch_confirm_frames,
    )
    if not frames:
        raise ValueError("window must contain at least one frame")
    ordered = tuple(frames)
    for frame in ordered:
        _validate_frame(frame)
    identity_ids = tuple(sorted(row.identity_id for row in ordered[0].identities))
    if any(
        tuple(sorted(row.identity_id for row in frame.identities)) != identity_ids
        for frame in ordered
    ):
        raise ValueError("identity set must be stable across the window")
    if any(left.frame_idx >= right.frame_idx for left, right in zip(ordered, ordered[1:])):
        raise ValueError("frames must be strictly increasing")

    state = {row.identity_id: row for row in ordered[0].identities}
    results: list[FrameOwnershipResult] = []
    previous_frame: int | None = None
    for frame in ordered:
        frame_gap = 1 if previous_frame is None else frame.frame_idx - previous_frame
        incoming = {row.identity_id: row for row in frame.identities}
        instances = {row.instance_id: row for row in frame.instances}
        eligible = {
            instance_id: row
            for instance_id, row in instances.items()
            if row.seed_status == "player_candidate"
        }
        eligible_ids = tuple(sorted(eligible))
        locked: dict[str, str] = {}
        blocked = 0
        next_challenger: dict[str, tuple[str | None, int]] = {}
        pair_payloads: dict[tuple[str, str], tuple[float, float | None, bool]] = {}
        stay_payloads: dict[tuple[str, str], tuple[float, float | None, bool]] = {}

        for identity_id in identity_ids:
            identity = replace(
                state[identity_id],
                cannot_link_instance_ids=tuple(
                    sorted(
                        set(state[identity_id].cannot_link_instance_ids)
                        | set(incoming[identity_id].cannot_link_instance_ids)
                    )
                ),
            )
            state[identity_id] = identity
            strict_costs: dict[str, tuple[float, float | None, bool]] = {}
            for instance_id, instance in eligible.items():
                payload = _pair_cost(
                    identity,
                    instance,
                    frame_gap=frame_gap,
                    maximum_motion_cost=maximum_motion_cost,
                    maximum_appearance_distance=maximum_appearance_distance,
                    motion_weight=motion_weight,
                    appearance_weight=appearance_weight,
                    sam_consistency_bonus=sam_consistency_bonus,
                    minimum_directional_iou=minimum_directional_iou,
                    strict=True,
                )
                stay = _pair_cost(
                    identity,
                    instance,
                    frame_gap=frame_gap,
                    maximum_motion_cost=maximum_motion_cost,
                    maximum_appearance_distance=maximum_appearance_distance,
                    motion_weight=motion_weight,
                    appearance_weight=appearance_weight,
                    sam_consistency_bonus=sam_consistency_bonus,
                    minimum_directional_iou=minimum_directional_iou,
                    strict=False,
                )
                pair_payloads[(identity_id, instance_id)] = payload
                stay_payloads[(identity_id, instance_id)] = stay
                strict_costs[instance_id] = payload

            incumbent_id = (
                identity.previous_instance_id
                if identity.previous_instance_id in eligible
                and identity.previous_instance_id not in identity.cannot_link_instance_ids
                else None
            )
            challenger_id, challenger_cost = _best_challenger(strict_costs, incumbent_id)
            incumbent_cost = strict_costs[incumbent_id][0] if incumbent_id is not None else INF
            if incumbent_id is not None:
                better = (
                    challenger_id is not None
                    and challenger_cost + minimum_switch_margin < incumbent_cost
                )
                if better:
                    streak = (
                        identity.challenger_streak + 1
                        if identity.challenger_instance_id == challenger_id
                        else 1
                    )
                    next_challenger[identity_id] = (challenger_id, streak)
                    if streak < switch_confirm_frames:
                        locked[identity_id] = incumbent_id
                        blocked += 1
                else:
                    next_challenger[identity_id] = (None, 0)
                    locked[identity_id] = incumbent_id
            else:
                next_challenger[identity_id] = (None, 0)

        matrix = np.full((len(identity_ids), len(eligible_ids) + len(identity_ids)), REJECT_COST, dtype=np.float64)
        for row_index, identity_id in enumerate(identity_ids):
            lock_id = locked.get(identity_id)
            for column, instance_id in enumerate(eligible_ids):
                if lock_id is not None and instance_id != lock_id:
                    matrix[row_index, column] = INF
                    continue
                payload = stay_payloads[(identity_id, instance_id)] if lock_id == instance_id else pair_payloads[(identity_id, instance_id)]
                cost = payload[0]
                if lock_id == instance_id and cost >= INF:
                    cost = REJECT_COST - 1.0
                matrix[row_index, column] = cost

        chosen: dict[str, str] = {}
        if identity_ids:
            rows, columns = linear_sum_assignment(matrix)
            for row_index, column in zip(rows, columns):
                if column >= len(eligible_ids) or matrix[row_index, column] >= REJECT_COST:
                    continue
                chosen[identity_ids[int(row_index)]] = eligible_ids[int(column)]

        assignments: list[IdentityAssignment] = []
        used: set[str] = set()
        memory_conflict_updates = 0
        forced = 0
        tracker_conflicts = 0
        next_state: dict[str, OwnershipIdentity] = {}
        for identity_id in identity_ids:
            identity = state[identity_id]
            instance_id = chosen.get(identity_id)
            if instance_id in used:
                instance_id = None
            instance = eligible.get(instance_id) if instance_id is not None else None
            if instance_id is not None:
                used.add(instance_id)
            payload = (
                stay_payloads[(identity_id, instance_id)]
                if instance_id is not None and locked.get(identity_id) == instance_id
                else pair_payloads.get((identity_id, instance_id), (None, None, False))
                if instance_id is not None
                else (None, None, False)
            )
            cost, _distance, appearance_conflict = payload if instance_id is not None else (None, None, False)
            if instance_id is not None and cost is not None and cost >= REJECT_COST:
                forced += 1
                instance_id = None
                instance = None
                cost = None
                appearance_conflict = False
            challenger_id, _challenger_cost = _best_challenger(
                {
                    other_id: pair_payloads[(identity_id, other_id)]
                    for other_id in eligible_ids
                },
                instance_id,
            )
            margin = None
            if instance_id is not None and cost is not None and challenger_id is not None:
                margin = pair_payloads[(identity_id, challenger_id)][0] - cost
            transfer = (
                instance_id is not None
                and identity.previous_instance_id is not None
                and instance_id != identity.previous_instance_id
            )
            freeze = bool(
                appearance_conflict
                or (identity_id in locked and transfer is False and next_challenger[identity_id][1] > 0)
            )
            memory_ok = (
                instance is not None
                and instance.appearance is not None
                and not appearance_conflict
                and not freeze
            )
            if memory_ok and appearance_conflict:
                memory_conflict_updates += 1
            if instance is not None and instance.seed_status != "player_candidate":
                instance_id = None
                instance = None
                memory_ok = False
            if (
                instance is not None
                and identity.expected_tracker_tracklet_id is not None
                and instance.tracker_tracklet_id is not None
                and instance.tracker_tracklet_id != identity.expected_tracker_tracklet_id
            ):
                tracker_conflicts += 1
            if instance_id is None:
                status, reason = "dormant", "no_unique_eligible_instance"
            elif freeze:
                status, reason = "pending_hysteresis", "incumbent_held_for_stability"
            else:
                status, reason = "assigned", "joint_one_to_one"
            assignments.append(
                IdentityAssignment(
                    identity_id,
                    instance_id,
                    status,
                    None if cost is None or cost >= INF else float(cost),
                    None if margin is None or margin >= INF / 2 else float(margin),
                    memory_ok,
                    transfer,
                    reason,
                )
            )
            challenger_keep, streak_keep = next_challenger[identity_id]
            next_state[identity_id] = replace(
                identity,
                previous_instance_id=instance_id if instance is not None else None,
                previous_bbox=instance.bbox if instance is not None else identity.previous_bbox,
                appearance_memory=identity.appearance_memory,
                challenger_instance_id=challenger_keep,
                challenger_streak=streak_keep,
            )
        occupied = [row.instance_id for row in assignments if row.instance_id is not None]
        collisions = len(occupied) - len(set(occupied))
        non_player = sum(
            1
            for row in assignments
            if row.instance_id is not None and instances[row.instance_id].seed_status != "player_candidate"
        )
        result = FrameOwnershipResult(
            frame.frame_idx,
            tuple(assignments),
            collisions,
            non_player,
            forced,
            memory_conflict_updates,
            sum(row.instance_id is not None for row in assignments),
            sum(row.status == "dormant" for row in assignments),
            sum(row.seed_status == "non_player_or_unavailable" for row in frame.instances),
            tracker_conflicts,
            blocked,
        )
        results.append(result)
        state = next_state
        previous_frame = frame.frame_idx

    all_assignments = [row for frame in results for row in frame.assignments]
    return WindowOwnershipReport(
        tuple(results),
        identity_ids,
        sum(row.instance_id is not None for row in all_assignments),
        sum(row.status == "dormant" for row in all_assignments),
        sum(row.status == "pending_hysteresis" for row in all_assignments),
        sum(frame.collision_count for frame in results),
        sum(frame.non_player_assigned for frame in results),
        sum(frame.forced_assignment for frame in results),
        sum(frame.memory_updated_on_conflict for frame in results),
        sum(frame.hysteresis_blocked_switches for frame in results),
        sum(frame.tracker_consistency_conflicts for frame in results),
        sum(frame.false_human_seed_rejected for frame in results),
        None,
    )
