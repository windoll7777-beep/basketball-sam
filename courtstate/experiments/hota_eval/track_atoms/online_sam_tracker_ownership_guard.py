"""Online guard that prevents a SAM mask path from stealing tracker identity."""

from __future__ import annotations

from dataclasses import dataclass, field


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class SamTrackerObservation:
    sam_object_id: int
    matched_tracklet_id: int | None
    match_iou: float
    sam_bbox: BBox | None
    expected_tracker_bbox: BBox | None


@dataclass(frozen=True)
class SamOwnershipDecision:
    identity_id: int
    sam_object_id: int
    expected_tracklet_id: int
    observed_tracklet_id: int | None
    status: str
    output_bbox: BBox | None
    output_source: str
    conflict_streak: int
    memory_update_allowed: bool
    identity_transfer_allowed: bool = False
    request_sam_reseed: bool = False
    advisory_only: bool = True


@dataclass
class _OwnershipState:
    identity_id: int
    expected_tracklet_id: int
    conflict_tracklet_id: int | None = None
    conflict_streak: int = 0
    previous_tracker_bbox: BBox | None = None
    last_tracker_bbox: BBox | None = None
    last_tracker_frame: int | None = None
    sam_path_rejected: bool = False
    unverified_streak: int = 0
    activation_frame: int = 0
    reseed_requested: bool = False


def _predict_tracker_bbox(state: _OwnershipState, frame_idx: int) -> BBox | None:
    if state.last_tracker_bbox is None or state.last_tracker_frame is None:
        return None
    gap = frame_idx - state.last_tracker_frame
    if gap < 1 or gap > 12:
        return None
    if state.previous_tracker_bbox is None:
        return state.last_tracker_bbox
    delta = tuple(last - previous for last, previous in zip(state.last_tracker_bbox, state.previous_tracker_bbox))
    return tuple(last + change * gap for last, change in zip(state.last_tracker_bbox, delta))  # type: ignore[return-value]


@dataclass
class OnlineSamTrackerOwnershipGuard:
    """Keep identity on its registered tracker path; SAM only supplies shape."""

    minimum_match_iou: float = 0.45
    persistent_conflict_frames: int = 3
    _states: dict[int, _OwnershipState] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not 0 < self.minimum_match_iou <= 1 or self.persistent_conflict_frames < 2:
            raise ValueError("invalid SAM/tracker ownership parameters")

    def register(
        self,
        sam_object_id: int,
        identity_id: int,
        expected_tracklet_id: int,
        *,
        activation_frame: int = 0,
    ) -> None:
        if min(sam_object_id, identity_id, expected_tracklet_id, activation_frame) < 0 or sam_object_id in self._states:
            raise ValueError("invalid or duplicate ownership registration")
        self._states[sam_object_id] = _OwnershipState(
            identity_id,
            expected_tracklet_id,
            activation_frame=activation_frame,
        )

    def update(self, frame_idx: int, observations: list[SamTrackerObservation]) -> list[SamOwnershipDecision]:
        if frame_idx < 0 or len({row.sam_object_id for row in observations}) != len(observations):
            raise ValueError("invalid frame observations")
        unknown = {row.sam_object_id for row in observations} - set(self._states)
        if unknown:
            raise ValueError("unregistered SAM object")

        # A tracker observation is exclusive. If duplicate SAM masks claim it,
        # only its registered owner may use it; all other claims are rejected.
        claims: dict[int, list[SamTrackerObservation]] = {}
        for row in observations:
            if row.matched_tracklet_id is not None and row.match_iou >= self.minimum_match_iou:
                claims.setdefault(row.matched_tracklet_id, []).append(row)

        decisions = []
        for row in sorted(observations, key=lambda value: value.sam_object_id):
            state = self._states[row.sam_object_id]
            if frame_idx < state.activation_frame:
                decisions.append(SamOwnershipDecision(
                    state.identity_id, row.sam_object_id, state.expected_tracklet_id,
                    row.matched_tracklet_id, "prebootstrap_advisory", None,
                    "unavailable", 0, False,
                ))
                continue
            if row.expected_tracker_bbox is not None:
                state.previous_tracker_bbox, state.last_tracker_bbox = state.last_tracker_bbox, row.expected_tracker_bbox
                state.last_tracker_frame = frame_idx
            verified = row.match_iou >= self.minimum_match_iou and row.matched_tracklet_id is not None
            expected = verified and row.matched_tracklet_id == state.expected_tracklet_id
            duplicate_claim = verified and len(claims.get(int(row.matched_tracklet_id), [])) > 1
            registered_owner_present = duplicate_claim and any(
                self._states[candidate.sam_object_id].expected_tracklet_id == row.matched_tracklet_id
                for candidate in claims[int(row.matched_tracklet_id)]
            )

            if expected and not (duplicate_claim and registered_owner_present and state.expected_tracklet_id != row.matched_tracklet_id):
                state.conflict_tracklet_id = None
                state.conflict_streak = 0
                state.sam_path_rejected = False
                state.unverified_streak = 0
                state.reseed_requested = False
                decisions.append(SamOwnershipDecision(
                    state.identity_id, row.sam_object_id, state.expected_tracklet_id,
                    row.matched_tracklet_id, "sam_mask_accepted", row.sam_bbox,
                    "sam_mask", 0, True,
                ))
                continue

            conflict_id = row.matched_tracklet_id if verified else None
            state.unverified_streak += 1
            if conflict_id is not None:
                state.conflict_streak = state.conflict_streak + 1 if state.conflict_tracklet_id == conflict_id else 1
                state.conflict_tracklet_id = conflict_id
            else:
                state.conflict_tracklet_id = None
                state.conflict_streak = 0
            persistent = state.conflict_streak >= self.persistent_conflict_frames
            state.sam_path_rejected = state.sam_path_rejected or persistent
            reseed_required = state.sam_path_rejected or state.unverified_streak >= self.persistent_conflict_frames
            emit_reseed = reseed_required and not state.reseed_requested
            state.reseed_requested = state.reseed_requested or reseed_required
            fallback_bbox = row.expected_tracker_bbox or _predict_tracker_bbox(state, frame_idx)
            if fallback_bbox is not None:
                status, bbox, source = (
                    ("sam_path_rejected" if state.sam_path_rejected else "sam_conflict_pending"),
                    fallback_bbox,
                    "tracker_fallback" if row.expected_tracker_bbox is not None else "tracker_prediction_pending",
                )
            else:
                status, bbox, source = (
                    ("dormant_reseed_required" if state.sam_path_rejected else "dormant_pending"),
                    None,
                    "unavailable",
                )
            decisions.append(SamOwnershipDecision(
                state.identity_id, row.sam_object_id, state.expected_tracklet_id,
                row.matched_tracklet_id, status, bbox, source,
                state.conflict_streak, False,
                request_sam_reseed=emit_reseed,
            ))
        return decisions
