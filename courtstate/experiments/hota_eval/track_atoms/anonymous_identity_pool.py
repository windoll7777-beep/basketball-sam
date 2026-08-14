"""Fail-closed global ownership for persistent anonymous player identities."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

import numpy as np
from scipy.optimize import linear_sum_assignment

from anonymous_part_appearance import AnonymousPartAppearance, part_match_distance


@dataclass(frozen=True)
class OwnershipEdge:
    identity_id: int
    observation_id: int
    appearance_distance: float | None
    motion_distance: float | None
    mask_iou: float | None
    appearance_conflict: bool = False
    hard_conflict: bool = False


@dataclass(frozen=True)
class OwnershipDecision:
    identity_id: int | None
    observation_id: int | None
    status: str
    cost: float | None
    memory_update_allowed: bool


@dataclass(frozen=True)
class FrameObservation:
    observation_id: int
    bbox: tuple[float, float, float, float]
    descriptors: dict[str, np.ndarray | None]
    mask: np.ndarray | None
    clean: bool


@dataclass
class _IdentityState:
    identity_id: int
    appearance: AnonymousPartAppearance = field(default_factory=AnonymousPartAppearance)
    last_bbox: tuple[float, float, float, float] | None = None
    previous_bbox: tuple[float, float, float, float] | None = None
    last_mask: np.ndarray | None = None
    last_frame: int | None = None
    last_observation_id: int | None = None
    status: str = "warming"


def _edge_cost(edge: OwnershipEdge) -> float | None:
    if edge.hard_conflict or edge.appearance_conflict:
        return None
    available = 0
    total = 0.0
    if edge.appearance_distance is not None:
        total += 0.55 * edge.appearance_distance
        available += 1
    if edge.motion_distance is not None:
        total += 0.25 * edge.motion_distance
        available += 1
    if edge.mask_iou is not None:
        total += 0.20 * (1.0 - edge.mask_iou)
        available += 1
    return total if available >= 2 else None


def resolve_frame_ownership(
    identity_ids: list[int],
    observation_ids: list[int],
    edges: list[OwnershipEdge],
    *,
    dormant_cost: float = 0.60,
    acceptance_cost: float = 0.50,
    clean_observation_ids: frozenset[int] = frozenset(),
) -> list[OwnershipDecision]:
    """Assign a frame globally; duplicate ownership and forced matches are impossible."""
    identities = sorted(set(identity_ids))
    observations = sorted(set(observation_ids))
    if len(identities) != len(identity_ids) or len(observations) != len(observation_ids):
        raise ValueError("identity and observation ids must be unique")
    if not 0.0 < acceptance_cost <= dormant_cost <= 1.0:
        raise ValueError("invalid ownership costs")
    edge_map = {(edge.identity_id, edge.observation_id): edge for edge in edges}
    if len(edge_map) != len(edges):
        raise ValueError("duplicate ownership edge")
    unknown = [key for key in edge_map if key[0] not in identities or key[1] not in observations]
    if unknown:
        raise ValueError("ownership edge references unknown id")

    # One private dummy column per identity makes dormant/no-assignment a real
    # candidate instead of forcing an identity onto the nearest visible person.
    matrix = np.full((len(identities), len(observations) + len(identities)), 1e6, dtype=np.float64)
    costs: dict[tuple[int, int], float] = {}
    for row, identity_id in enumerate(identities):
        matrix[row, len(observations) + row] = dormant_cost
        for column, observation_id in enumerate(observations):
            edge = edge_map.get((identity_id, observation_id))
            cost = None if edge is None else _edge_cost(edge)
            if cost is not None and cost <= acceptance_cost:
                matrix[row, column] = cost
                costs[(identity_id, observation_id)] = cost
    rows, columns = linear_sum_assignment(matrix)
    claimed: set[int] = set()
    decisions: list[OwnershipDecision] = []
    for row, column in zip(rows, columns):
        identity_id = identities[int(row)]
        if column < len(observations) and matrix[row, column] < 1e5:
            observation_id = observations[int(column)]
            claimed.add(observation_id)
            edge = edge_map[(identity_id, observation_id)]
            decisions.append(OwnershipDecision(
                identity_id, observation_id, "active", costs[(identity_id, observation_id)],
                observation_id in clean_observation_ids and not edge.appearance_conflict,
            ))
        else:
            decisions.append(OwnershipDecision(identity_id, None, "dormant", dormant_cost, False))
    for observation_id in observations:
        if observation_id not in claimed:
            status = "new_anonymous" if observation_id in clean_observation_ids else "pending"
            decisions.append(OwnershipDecision(None, observation_id, status, None, False))
    return sorted(decisions, key=lambda row: (
        row.identity_id is None, row.identity_id if row.identity_id is not None else row.observation_id,
    ))


def _motion_distance(state: _IdentityState, bbox: tuple[float, float, float, float], frame_idx: int) -> float | None:
    if state.last_bbox is None or state.last_frame is None:
        return None
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    last_cx = (state.last_bbox[0] + state.last_bbox[2]) / 2.0
    last_cy = (state.last_bbox[1] + state.last_bbox[3]) / 2.0
    if state.previous_bbox is not None and frame_idx == state.last_frame + 1:
        previous_cx = (state.previous_bbox[0] + state.previous_bbox[2]) / 2.0
        previous_cy = (state.previous_bbox[1] + state.previous_bbox[3]) / 2.0
        last_cx += last_cx - previous_cx
        last_cy += last_cy - previous_cy
    scale = max(16.0, state.last_bbox[3] - state.last_bbox[1])
    return min(1.0, float(np.hypot(cx - last_cx, cy - last_cy) / scale))


def _mask_iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    union = int(np.logical_or(left, right).sum())
    return float(np.logical_and(left, right).sum() / union) if union else None


@dataclass
class AnonymousIdentityPool:
    """Persistent memory and one-to-one ownership across frame observations."""

    appearance_conflict_threshold: float = 0.45
    dormant_cost: float = 0.60
    acceptance_cost: float = 0.50
    minimum_new_identity_frames: int = 2
    minimum_reacquire_frames: int = 3
    reacquire_appearance_threshold: float = 0.30
    allow_dormant_reacquisition: bool = True
    reacquire_margin: float = 0.08
    _states: dict[int, _IdentityState] = field(default_factory=dict, init=False)
    _next_identity_id: int = field(default=1, init=False)
    _pending_clean_streaks: dict[int, int] = field(default_factory=dict, init=False)
    _conflict_streaks: dict[tuple[int, int], int] = field(default_factory=dict, init=False)
    _reacquire_streaks: dict[tuple[int, int], int] = field(default_factory=dict, init=False)
    _last_owner_by_observation: dict[int, tuple[int, int]] = field(default_factory=dict, init=False)

    def step(self, frame_idx: int, observations: list[FrameObservation]) -> list[OwnershipDecision]:
        if frame_idx < 0 or len({row.observation_id for row in observations}) != len(observations):
            raise ValueError("invalid frame observations")
        observation_ids = [row.observation_id for row in observations]
        by_observation = {row.observation_id: row for row in observations}
        clean_observation_ids = frozenset(row.observation_id for row in observations if row.clean)
        appearance_by_pair = {
            (identity_id, observation.observation_id): part_match_distance(
                state.appearance.references(), observation.descriptors,
            )
            for identity_id, state in self._states.items()
            for observation in observations
        }

        def unique_reacquire(identity_id: int, observation_id: int, value: float) -> bool:
            own = sorted(
                score for (candidate_identity, _), score in appearance_by_pair.items()
                if candidate_identity == identity_id and score is not None
            )
            competitors = sorted(
                score for (candidate_identity, candidate_observation), score in appearance_by_pair.items()
                if candidate_observation == observation_id
                and candidate_identity != identity_id
                and self._states[candidate_identity].status == "dormant"
                and score is not None
            )
            own_margin = len(own) == 1 or own[1] - value >= self.reacquire_margin
            competitor_margin = not competitors or competitors[0] - value >= self.reacquire_margin
            return value == own[0] and own_margin and competitor_margin

        edges = []
        plausible_dormant_observations: set[int] = set()
        for identity_id, state in sorted(self._states.items()):
            references = state.appearance.references()
            for observation in observations:
                appearance = appearance_by_pair[(identity_id, observation.observation_id)]
                key = (identity_id, observation.observation_id)
                conflicts = appearance is not None and appearance >= self.appearance_conflict_threshold
                self._conflict_streaks[key] = self._conflict_streaks.get(key, 0) + 1 if conflicts else 0
                consecutive_owner = (
                    state.status == "active"
                    and state.last_frame == frame_idx - 1
                    and state.last_observation_id == observation.observation_id
                )
                plausible_reacquire = (
                    self.allow_dormant_reacquisition
                    and
                    state.status == "dormant"
                    and appearance is not None
                    and appearance <= self.reacquire_appearance_threshold
                    and unique_reacquire(identity_id, observation.observation_id, appearance)
                )
                self._reacquire_streaks[key] = self._reacquire_streaks.get(key, 0) + 1 if plausible_reacquire else 0
                if plausible_reacquire:
                    plausible_dormant_observations.add(observation.observation_id)
                reacquire_blocked = state.status == "dormant" and (
                    not self.allow_dormant_reacquisition
                    or self._reacquire_streaks[key] < self.minimum_reacquire_frames
                )
                edges.append(OwnershipEdge(
                    identity_id=identity_id,
                    observation_id=observation.observation_id,
                    appearance_distance=(
                        None if consecutive_owner and conflicts and self._conflict_streaks[key] < 3 else appearance
                    ),
                    motion_distance=_motion_distance(state, observation.bbox, frame_idx),
                    mask_iou=_mask_iou(state.last_mask, observation.mask) if state.last_frame == frame_idx - 1 else None,
                    # A current owner is not evicted by a single contaminated
                    # frame. A dormant identity, conversely, needs repeated
                    # strong appearance evidence before it can return.
                    appearance_conflict=(self._conflict_streaks[key] >= 3),
                    hard_conflict=reacquire_blocked,
                ))
        edge_by_pair = {(edge.identity_id, edge.observation_id): edge for edge in edges}
        locked: list[OwnershipDecision] = []
        locked_identities: set[int] = set()
        locked_observations: set[int] = set()
        for identity_id, state in sorted(self._states.items()):
            observation_id = state.last_observation_id
            if (
                state.status == "active"
                and state.last_frame == frame_idx - 1
                and observation_id in by_observation
                and by_observation[observation_id].clean
                and self._conflict_streaks.get((identity_id, observation_id), 0) < 3
            ):
                edge = edge_by_pair[(identity_id, observation_id)]
                cost = _edge_cost(edge)
                if cost is not None and cost <= self.acceptance_cost:
                    locked.append(OwnershipDecision(
                        identity_id, observation_id, "active", cost,
                        observation_id in clean_observation_ids,
                    ))
                    locked_identities.add(identity_id)
                    locked_observations.add(observation_id)
        remaining_edges = [
            edge for edge in edges
            if edge.identity_id not in locked_identities and edge.observation_id not in locked_observations
        ]
        decisions = locked + resolve_frame_ownership(
            [identity_id for identity_id in self._states if identity_id not in locked_identities],
            [observation_id for observation_id in observation_ids if observation_id not in locked_observations],
            remaining_edges,
            dormant_cost=self.dormant_cost,
            acceptance_cost=self.acceptance_cost,
            clean_observation_ids=frozenset(
                row.observation_id for row in observations
                if row.clean and row.observation_id not in locked_observations
            ),
        )
        normalized: list[OwnershipDecision] = []
        unclaimed = {row.observation_id for row in decisions if row.status in {"new_anonymous", "pending"}}
        self._pending_clean_streaks = {
            observation_id: self._pending_clean_streaks.get(observation_id, 0) + 1
            for observation_id in unclaimed
            if by_observation[observation_id].clean
        }
        for decision in decisions:
            if decision.status == "new_anonymous":
                prior = self._last_owner_by_observation.get(decision.observation_id)
                if (
                    prior is not None
                    and prior[1] == frame_idx - 1
                    and self._states[prior[0]].status == "dormant"
                ):
                    self._last_owner_by_observation[decision.observation_id] = (prior[0], frame_idx)
                    normalized.append(OwnershipDecision(None, decision.observation_id, "pending", None, False))
                    continue
                if decision.observation_id in plausible_dormant_observations:
                    normalized.append(OwnershipDecision(None, decision.observation_id, "pending", None, False))
                    continue
                if self._pending_clean_streaks.get(decision.observation_id, 0) < self.minimum_new_identity_frames:
                    normalized.append(OwnershipDecision(None, decision.observation_id, "pending", None, False))
                    continue
                identity_id = self._next_identity_id
                self._next_identity_id += 1
                state = _IdentityState(identity_id)
                self._states[identity_id] = state
                decision = OwnershipDecision(identity_id, decision.observation_id, "active", None, True)
                self._pending_clean_streaks.pop(decision.observation_id, None)
            if decision.identity_id is not None:
                state = self._states[decision.identity_id]
                state.status = decision.status
                if decision.observation_id is not None:
                    observation = by_observation[decision.observation_id]
                    state.appearance.assess(observation.descriptors, clean=decision.memory_update_allowed)
                    state.previous_bbox, state.last_bbox = state.last_bbox, observation.bbox
                    state.last_mask = None if observation.mask is None else observation.mask.copy()
                    state.last_frame = frame_idx
                    state.last_observation_id = observation.observation_id
                    self._last_owner_by_observation[observation.observation_id] = (state.identity_id, frame_idx)
                normalized.append(decision)
            else:
                normalized.append(decision)
        return normalized

    def statuses(self) -> dict[int, str]:
        return {identity_id: state.status for identity_id, state in sorted(self._states.items())}
