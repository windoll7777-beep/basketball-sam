import pytest

import numpy as np

from anonymous_identity_pool import (
    AnonymousIdentityPool,
    FrameObservation,
    OwnershipEdge,
    resolve_frame_ownership,
)


def edge(identity: int, observation: int, *, appearance: float = 0.1, motion: float = 0.1, iou: float = 0.8, conflict: bool = False) -> OwnershipEdge:
    return OwnershipEdge(identity, observation, appearance, motion, iou, conflict)


def test_two_identities_cannot_claim_the_same_person() -> None:
    decisions = resolve_frame_ownership(
        [2, 3], [30], [edge(2, 30, appearance=0.30), edge(3, 30, appearance=0.05)],
    )
    assert [(row.identity_id, row.observation_id, row.status) for row in decisions] == [
        (2, None, "dormant"), (3, 30, "active"),
    ]


def test_disappeared_identity_goes_dormant_instead_of_taking_neighbor() -> None:
    decisions = resolve_frame_ownership(
        [2, 3], [30], [edge(2, 30, conflict=True), edge(3, 30)],
    )
    assert decisions[0].status == "dormant"
    assert decisions[1].observation_id == 30


def test_unclaimed_clean_observation_becomes_new_anonymous() -> None:
    decisions = resolve_frame_ownership([], [44], [], clean_observation_ids=frozenset({44}))
    assert len(decisions) == 1
    assert decisions[0].status == "new_anonymous" and decisions[0].identity_id is None


def test_unclean_unclaimed_observation_stays_pending() -> None:
    decision = resolve_frame_ownership([], [44], [])[0]
    assert decision.status == "pending" and decision.memory_update_allowed is False


def test_memory_updates_only_for_clean_accepted_assignment() -> None:
    decision = resolve_frame_ownership(
        [1], [7], [edge(1, 7)], clean_observation_ids=frozenset({7}),
    )[0]
    assert decision.status == "active" and decision.memory_update_allowed is True


def test_edges_need_two_independent_available_cues() -> None:
    decision = resolve_frame_ownership(
        [1], [7], [OwnershipEdge(1, 7, None, None, 0.99)],
    )[0]
    assert decision.status == "dormant"


def test_duplicate_edges_fail_closed() -> None:
    with pytest.raises(ValueError, match="duplicate ownership edge"):
        resolve_frame_ownership([1], [7], [edge(1, 7), edge(1, 7)])


def observation(observation_id: int, x: float, value: int, *, clean: bool = True) -> FrameObservation:
    descriptor = np.zeros(96, dtype=np.float32)
    descriptor[value] = 1.0
    mask = np.zeros((20, 60), dtype=bool)
    mask[4:16, int(x):int(x) + 8] = True
    return FrameObservation(
        observation_id, (x, 2.0, x + 8.0, 18.0),
        {"head": descriptor, "torso": descriptor, "lower": descriptor}, mask, clean,
    )


def test_stateful_pool_does_not_let_disappeared_identity_take_neighbor() -> None:
    pool = AnonymousIdentityPool()
    for frame_idx in range(6):
        pool.step(frame_idx, [observation(10, 5, 1), observation(20, 40, 2)])
    decisions = pool.step(6, [observation(20, 40, 2)])
    active = [row for row in decisions if row.status == "active"]
    dormant = [row for row in decisions if row.status == "dormant"]
    assert len(active) == 1 and active[0].identity_id == 2 and active[0].observation_id == 20
    assert len(dormant) == 1 and dormant[0].identity_id == 1


def test_contaminated_observation_is_pending_not_written_to_memory() -> None:
    pool = AnonymousIdentityPool()
    decision = pool.step(0, [observation(10, 5, 1, clean=False)])[0]
    assert decision.status == "pending" and decision.identity_id is None


def test_new_identity_requires_repeated_clean_observation() -> None:
    pool = AnonymousIdentityPool(minimum_new_identity_frames=2)
    first = pool.step(0, [observation(10, 5, 1)])[0]
    second = pool.step(1, [observation(10, 5, 1)])[0]
    assert first.status == "pending" and first.identity_id is None
    assert second.status == "active" and second.identity_id == 1


def test_dormant_identity_is_not_immediately_recycled_to_plausible_neighbor() -> None:
    pool = AnonymousIdentityPool(minimum_reacquire_frames=3)
    for frame_idx in range(6):
        pool.step(frame_idx, [observation(10, 5, 1), observation(20, 40, 2)])
    pool.step(6, [observation(20, 40, 2)])
    candidate = observation(30, 7, 1)
    first = pool.step(7, [observation(20, 40, 2), candidate])
    second = pool.step(8, [observation(20, 40, 2), candidate])
    assert all(not (row.identity_id == 1 and row.status == "active") for row in first + second)
    assert any(row.observation_id == 30 and row.status == "pending" for row in first)


def test_current_owner_survives_single_frame_appearance_noise() -> None:
    pool = AnonymousIdentityPool()
    for frame_idx in range(6):
        pool.step(frame_idx, [observation(10, 5, 1)])
    noisy = pool.step(6, [observation(10, 6, 3)])
    assert any(row.identity_id == 1 and row.observation_id == 10 and row.status == "active" for row in noisy)


def test_recent_observation_lineage_is_not_reissued_as_new_identity() -> None:
    pool = AnonymousIdentityPool()
    for frame_idx in range(6):
        pool.step(frame_idx, [observation(10, 5, 1)])
    for frame_idx in range(6, 9):
        decisions = pool.step(frame_idx, [observation(10, 5, 3)])
    decisions = pool.step(9, [observation(10, 5, 3)])
    assert any(row.observation_id == 10 and row.status == "pending" for row in decisions)
    assert len(pool.statuses()) == 1


def test_clean_active_owners_are_not_globally_rearranged_without_risk() -> None:
    pool = AnonymousIdentityPool()
    for frame_idx in range(6):
        pool.step(frame_idx, [observation(10, 5, 1), observation(20, 40, 2)])
    # A one-frame appearance reversal must not reshuffle two clean visible owners.
    decisions = pool.step(6, [observation(10, 6, 2), observation(20, 39, 1)])
    active = {(row.identity_id, row.observation_id) for row in decisions if row.status == "active"}
    assert active == {(1, 10), (2, 20)}
