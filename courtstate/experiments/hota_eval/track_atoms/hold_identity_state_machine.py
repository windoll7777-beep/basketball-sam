"""Hold identity state machine: seed gate, keep IDs, no dual occupy, no static boxes."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from contact_identity_reacquire import IdentityMemory, boxes_are_separate, reacquire_pair
from gate_human_player_seed import HumanSeedEvidence, gate_human_player_seed
from hold_window_identity_assignment import HoldAssignment, assign_held_window_identities


BBox = tuple[float, float, float, float]
DEFAULT_MIN_DISPLACEMENT_PX = 1.5


@dataclass(frozen=True)
class HoldPersonInstance:
    instance_id: str
    bbox: BBox
    seed: HumanSeedEvidence
    displacement_px: float
    appearance: np.ndarray | None = None
    source_atom_id: str | None = None
    lifetime_displacement_px: float | None = None
    observation_count: int | None = None


@dataclass(frozen=True)
class HoldIdentityState:
    identity_id: str
    last_box: BBox | None
    last_frame: int | None
    appearance: np.ndarray | None
    source_atom_id: str | None
    status: str
    reason: str
    instance_id: str | None = None
    bbox: BBox | None = None


@dataclass(frozen=True)
class HoldFrameInput:
    frame_idx: int
    window_id: str
    instances: tuple[HoldPersonInstance, ...]


@dataclass(frozen=True)
class HoldFrameResult:
    frame_idx: int
    window_id: str
    identities: tuple[HoldIdentityState, ...]
    collision_count: int
    drawn_boxes: int
    rejected_non_player: int
    static_instances_rejected: int
    advisory_only: bool = True
    identity_assignment_allowed: bool = False


@dataclass(frozen=True)
class HoldStateMachineReport:
    assignment: HoldAssignment
    rejected_atoms: tuple[str, ...]
    frames: tuple[HoldFrameResult, ...]
    minted_identities: tuple[str, ...]
    pending_unlinked_atoms: tuple[str, ...]
    collision_count: int
    advisory_only: bool = True
    identity_assignment_allowed: bool = False
    physical_identity_claimed: bool = False
    production_promotion_allowed: bool = False
    test10_opened: bool = False


def _center_in_box(box: BBox, container: BBox) -> bool:
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    return container[0] <= cx <= container[2] and container[1] <= cy <= container[3]


def _instance_eligibility(
    instance: HoldPersonInstance,
    *,
    minimum_displacement_px: float,
) -> tuple[bool, str, str]:
    seed = gate_human_player_seed(instance.seed)
    if not seed.eligible_for_assignment:
        return False, seed.reason, seed.status
    # Single-frame stillness is not a reject: a live person may pause.
    # Only a long-lived track that never moved is treated as floor-locked.
    lifetime = instance.lifetime_displacement_px
    seen = instance.observation_count
    if (
        lifetime is not None
        and seen is not None
        and seen >= 8
        and lifetime < minimum_displacement_px
    ):
        return False, "static_or_unmoving_instance", seed.status
    return True, "moving_player", seed.status


def _to_memory(state: HoldIdentityState) -> IdentityMemory | None:
    if state.last_box is None or state.appearance is None or state.last_frame is None:
        return None
    return IdentityMemory(
        state.identity_id,
        state.appearance,
        state.last_box,
        state.last_frame,
        max(1.0, state.last_box[3] - state.last_box[1]),
    )


def _pending(
    state: HoldIdentityState,
    *,
    status: str,
    reason: str,
) -> HoldIdentityState:
    return replace(state, status=status, reason=reason, instance_id=None, bbox=None)


def _assigned(
    state: HoldIdentityState,
    instance: HoldPersonInstance,
    frame_idx: int,
    *,
    status: str,
    reason: str,
) -> HoldIdentityState:
    appearance = instance.appearance if instance.appearance is not None else state.appearance
    return replace(
        state,
        last_box=instance.bbox,
        last_frame=frame_idx,
        appearance=appearance,
        status=status,
        reason=reason,
        instance_id=instance.instance_id,
        bbox=instance.bbox,
    )


def bootstrap_gated_hold_assignment(
    window_atoms: dict[str, tuple[str, ...]],
    linked_pairs: tuple[tuple[str, str], ...],
    *,
    window_order: tuple[str, ...],
    mint_new_identities_in: tuple[str, ...] | None,
    atom_seeds: dict[str, HumanSeedEvidence],
) -> tuple[HoldAssignment, tuple[str, ...]]:
    rejected: list[str] = []
    eligible_atoms: dict[str, tuple[str, ...]] = {}
    for window_id, atoms in window_atoms.items():
        kept: list[str] = []
        for atom_id in atoms:
            seed = atom_seeds.get(atom_id)
            if seed is not None and not gate_human_player_seed(seed).eligible_for_assignment:
                rejected.append(atom_id)
                continue
            kept.append(atom_id)
        eligible_atoms[window_id] = tuple(kept)
    rejected_set = set(rejected)
    links = tuple(
        (left, right)
        for left, right in linked_pairs
        if left not in rejected_set and right not in rejected_set
    )
    assignment = assign_held_window_identities(
        eligible_atoms,
        links,
        window_order=window_order,
        mint_new_identities_in=mint_new_identities_in,
    )
    return assignment, tuple(rejected)


def current_atom_for_identity(
    assignment: HoldAssignment,
    identity_id: str,
    window_id: str,
) -> str | None:
    for atom in assignment.atoms:
        if atom.identity_id == identity_id and atom.window_id == window_id:
            return atom.atom_id
    return None


def identities_from_assignment(assignment: HoldAssignment) -> tuple[HoldIdentityState, ...]:
    seen: list[str] = []
    for atom in assignment.atoms:
        if atom.identity_id is not None and atom.identity_id not in seen:
            seen.append(atom.identity_id)
    return tuple(
        HoldIdentityState(identity_id, None, None, None, None, "held", "bootstrapped")
        for identity_id in seen
    )


def _identities_with_unique_atom(
    identities: tuple[HoldIdentityState, ...],
    instances: tuple[HoldPersonInstance, ...],
) -> frozenset[str]:
    owned: set[str] = set()
    for state in identities:
        matches = [
            instance
            for instance in instances
            if state.source_atom_id is not None and instance.source_atom_id == state.source_atom_id
        ]
        if len(matches) == 1:
            owned.add(state.identity_id)
    return frozenset(owned)


def _claimants_for_instance(
    instance: HoldPersonInstance,
    identities: tuple[HoldIdentityState, ...],
    owned_atoms: frozenset[str],
) -> tuple[str, ...]:
    hits: list[str] = []
    for state in identities:
        atom_match = (
            instance.source_atom_id is not None and state.source_atom_id == instance.source_atom_id
        )
        if atom_match:
            hits.append(state.identity_id)
            continue
        if state.identity_id in owned_atoms:
            continue
        last = state.last_box
        if last is not None and _center_in_box(last, instance.bbox):
            hits.append(state.identity_id)
    return tuple(hits)


def _atom_reason(
    instances: tuple[HoldPersonInstance, ...],
    atom_id: str | None,
    *,
    minimum_displacement_px: float,
) -> str | None:
    if atom_id is None:
        return None
    reasons: list[str] = []
    for instance in instances:
        if instance.source_atom_id != atom_id:
            continue
        eligible, reason, _status = _instance_eligibility(
            instance, minimum_displacement_px=minimum_displacement_px
        )
        if eligible:
            return None
        reasons.append(reason)
    return reasons[0] if reasons else "missing_instance"


def step_hold_identity_frame(
    identities: tuple[HoldIdentityState, ...],
    frame: HoldFrameInput,
    *,
    minimum_displacement_px: float = DEFAULT_MIN_DISPLACEMENT_PX,
) -> HoldFrameResult:
    if minimum_displacement_px < 0:
        raise ValueError("minimum_displacement_px must be non-negative")
    seen_instances: set[str] = set()
    for instance in frame.instances:
        if not instance.instance_id:
            raise ValueError("instance_id is required")
        if instance.instance_id in seen_instances:
            raise ValueError("duplicate instance id")
        seen_instances.add(instance.instance_id)
    seen_identities: set[str] = set()
    for state in identities:
        if not state.identity_id:
            raise ValueError("identity_id is required")
        if state.identity_id in seen_identities:
            raise ValueError("duplicate identity id")
        seen_identities.add(state.identity_id)

    classifications = [
        (instance, *_instance_eligibility(instance, minimum_displacement_px=minimum_displacement_px))
        for instance in frame.instances
    ]
    eligible = tuple(instance for instance, ok, _reason, _status in classifications if ok)
    rejected_non_player = sum(
        1
        for _instance, ok, _reason, status in classifications
        if not ok and status == "non_player_or_unavailable"
    )
    static_rejected = sum(
        1 for _instance, ok, reason, _status in classifications if not ok and reason == "static_or_unmoving_instance"
    )

    owned_atoms = _identities_with_unique_atom(identities, eligible)
    merge_ids: set[str] = set()
    for instance in eligible:
        claimants = _claimants_for_instance(instance, identities, owned_atoms)
        if len(claimants) >= 2:
            merge_ids.update(claimants)

    used: set[str] = set()
    next_states: list[HoldIdentityState] = []

    for state in identities:
        if state.identity_id in merge_ids:
            next_states.append(_pending(state, status="pending_merge", reason="multiple_player_centers"))
            continue
        matches = [
            instance
            for instance in eligible
            if state.source_atom_id is not None and instance.source_atom_id == state.source_atom_id
        ]
        if len(matches) != 1:
            reason = _atom_reason(
                frame.instances, state.source_atom_id, minimum_displacement_px=minimum_displacement_px
            )
            next_states.append(
                _pending(
                    state,
                    status="pending",
                    reason=reason or "unlinked_no_unique_instance",
                )
            )
            continue
        instance = matches[0]
        if instance.instance_id in used:
            next_states.append(_pending(state, status="pending_merge", reason="instance_already_claimed"))
            continue
        updated = _assigned(state, instance, frame.frame_idx, status="held", reason="moving_player")
        used.add(instance.instance_id)
        next_states.append(updated)

    pending = [row for row in next_states if row.bbox is None]
    unused = [instance for instance in eligible if instance.instance_id not in used]
    separate = True
    for left_index, left in enumerate(unused):
        for right in unused[left_index + 1 :]:
            if not boxes_are_separate(left.bbox, right.bbox):
                separate = False
    recoverable = [row for row in pending if _to_memory(row) is not None]
    if len(recoverable) >= 2 and len(unused) >= 2 and separate:
        left_state, right_state = recoverable[0], recoverable[1]
        left_memory = _to_memory(left_state)
        right_memory = _to_memory(right_state)
        if left_memory is not None and right_memory is not None:
            candidates = [(instance.bbox, instance.appearance) for instance in unused]
            left_dec, right_dec = reacquire_pair(
                left_memory, right_memory, candidates, frame_idx=frame.frame_idx
            )
            recovered = {left_dec.identity_id: left_dec, right_dec.identity_id: right_dec}
            rebuilt: list[HoldIdentityState] = []
            for row in next_states:
                decision = recovered.get(row.identity_id)
                if decision is None or decision.bbox is None:
                    rebuilt.append(row)
                    continue
                match = next(instance for instance in unused if instance.bbox == decision.bbox)
                if match.instance_id in used:
                    rebuilt.append(row)
                    continue
                updated = _assigned(
                    row, match, frame.frame_idx, status="reacquired", reason=decision.reason
                )
                used.add(match.instance_id)
                rebuilt.append(updated)
            next_states = rebuilt

    collision = 0
    counts: dict[str, int] = {}
    for row in next_states:
        if row.instance_id is None:
            continue
        counts[row.instance_id] = counts.get(row.instance_id, 0) + 1
    collision = sum(1 for count in counts.values() if count > 1)
    drawn = sum(1 for row in next_states if row.bbox is not None)
    return HoldFrameResult(
        frame.frame_idx,
        frame.window_id,
        tuple(next_states),
        collision,
        drawn,
        rejected_non_player,
        static_rejected,
    )


def run_hold_identity_state_machine(
    window_atoms: dict[str, tuple[str, ...]],
    linked_pairs: tuple[tuple[str, str], ...],
    *,
    window_order: tuple[str, ...],
    mint_new_identities_in: tuple[str, ...],
    atom_seeds: dict[str, HumanSeedEvidence],
    frames: tuple[HoldFrameInput, ...],
    minimum_displacement_px: float = DEFAULT_MIN_DISPLACEMENT_PX,
) -> HoldStateMachineReport:
    assignment, rejected = bootstrap_gated_hold_assignment(
        window_atoms,
        linked_pairs,
        window_order=window_order,
        mint_new_identities_in=mint_new_identities_in,
        atom_seeds=atom_seeds,
    )
    states = identities_from_assignment(assignment)
    results: list[HoldFrameResult] = []
    for frame in frames:
        states = tuple(
            replace(
                state,
                source_atom_id=current_atom_for_identity(assignment, state.identity_id, frame.window_id)
                or state.source_atom_id,
            )
            for state in states
        )
        result = step_hold_identity_frame(
            states, frame, minimum_displacement_px=minimum_displacement_px
        )
        results.append(result)
        states = result.identities
    return HoldStateMachineReport(
        assignment,
        rejected,
        tuple(results),
        assignment.minted_identities,
        assignment.pending_unlinked_atoms,
        sum(row.collision_count for row in results),
    )
