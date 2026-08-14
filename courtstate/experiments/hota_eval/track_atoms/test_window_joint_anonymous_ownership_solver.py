from __future__ import annotations

import numpy as np

from window_joint_anonymous_ownership_solver import (
    FrameOwnershipInput,
    OwnershipIdentity,
    OwnershipInstance,
    require_complete_window_decisions,
    solve_window_joint_anonymous_ownership,
)


def descriptor(index: int) -> np.ndarray:
    value = np.zeros(8, dtype=np.float32)
    value[index] = 1.0
    return value


def box(x: float) -> tuple[float, float, float, float]:
    return (x, 10.0, x + 20.0, 90.0)


def instance(
    instance_id: str,
    x: float,
    *,
    seed: str = "player_candidate",
    appearance: int | None = 0,
    tracker: int | None = None,
    directional_iou: float | None = None,
) -> OwnershipInstance:
    return OwnershipInstance(
        instance_id,
        box(x),
        seed,
        None if appearance is None else descriptor(appearance),
        directional_mask_iou=directional_iou,
        tracker_tracklet_id=tracker,
    )


def identity(
    identity_id: str,
    x: float,
    *,
    appearance: int | None = 0,
    previous_instance: str | None = None,
    cannot_link: tuple[str, ...] = (),
    tracker: int | None = None,
) -> OwnershipIdentity:
    return OwnershipIdentity(
        identity_id,
        previous_instance_id=previous_instance,
        previous_bbox=box(x),
        appearance_memory=None if appearance is None else descriptor(appearance),
        cannot_link_instance_ids=cannot_link,
        expected_tracker_tracklet_id=tracker,
    )


def assigned(report, frame_idx: int) -> dict[str, str | None]:
    frame = next(row for row in report.frames if row.frame_idx == frame_idx)
    return {row.identity_id: row.instance_id for row in frame.assignments}


def statuses(report, frame_idx: int) -> dict[str, str]:
    frame = next(row for row in report.frames if row.frame_idx == frame_idx)
    return {row.identity_id: row.status for row in frame.assignments}


def test_all_identities_are_solved_together_without_double_occupancy() -> None:
    frames = [
        FrameOwnershipInput(
            90,
            (
                identity("P03", 20, appearance=0, previous_instance="a", tracker=3),
                identity("P05", 80, appearance=1, previous_instance="b", tracker=5),
            ),
            (
                instance("a", 22, appearance=0, tracker=3),
                instance("b", 82, appearance=1, tracker=5),
            ),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    assert assigned(report, 90) == {"P03": "a", "P05": "b"}
    assert report.collision_count == 0
    assert report.frames[0].collision_count == 0


def test_two_identities_cannot_keep_the_same_person_instance() -> None:
    frames = [
        FrameOwnershipInput(
            172,
            (
                identity("P03", 40, appearance=0, previous_instance="left"),
                identity("P05", 48, appearance=1, previous_instance="right"),
            ),
            (instance("shared", 44, appearance=0),),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    owners = [instance_id for instance_id in assigned(report, 172).values() if instance_id == "shared"]
    assert owners == ["shared"]
    assert sum(status == "dormant" for status in statuses(report, 172).values()) == 1


def test_hoop_seed_never_receives_an_identity() -> None:
    frames = [
        FrameOwnershipInput(
            100,
            (identity("P08", 200, appearance=0, previous_instance="person"),),
            (
                instance("person", 198, appearance=0),
                instance("rim", 400, seed="non_player_or_unavailable", appearance=0),
            ),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    assert assigned(report, 100) == {"P08": "person"}
    assert report.non_player_assigned == 0
    assert report.false_human_seed_rejected == 1


def test_unknown_seed_stays_out_of_the_identity_pool() -> None:
    frames = [
        FrameOwnershipInput(
            101,
            (identity("P01", 20, appearance=0),),
            (instance("maybe", 22, seed="unknown", appearance=0),),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    assert assigned(report, 101) == {"P01": None}
    assert statuses(report, 101) == {"P01": "dormant"}


def test_single_frame_advantage_cannot_switch_owners() -> None:
    identities = (
        identity("P07", 20, appearance=0, previous_instance="left"),
        identity("P10", 80, appearance=1, previous_instance="right"),
    )
    frames = [
        FrameOwnershipInput(
            110,
            identities,
            (instance("left", 22, appearance=0), instance("right", 82, appearance=1)),
        ),
        FrameOwnershipInput(
            111,
            identities,
            (
                instance("left", 24, appearance=1, directional_iou=0.9),
                instance("right", 80, appearance=0, directional_iou=0.9),
            ),
        ),
    ]
    report = solve_window_joint_anonymous_ownership(frames, switch_confirm_frames=3)
    assert assigned(report, 111) == {"P07": "left", "P10": "right"}
    assert report.hysteresis_blocked_switches >= 1
    assert all(row.identity_transfer is False for row in report.frames[1].assignments)


def test_confirmed_margin_can_switch_after_the_stable_period() -> None:
    identities = (
        identity("P07", 20, appearance=0, previous_instance="left"),
        identity("P10", 80, appearance=1, previous_instance="right"),
    )
    frames = [
        FrameOwnershipInput(
            frame,
            identities,
            (
                instance("left", 80.0 + (frame - 120), appearance=1),
                instance("right", 20.0 + (frame - 120), appearance=0),
            ),
        )
        for frame in (120, 121, 122)
    ]
    report = solve_window_joint_anonymous_ownership(
        frames,
        switch_confirm_frames=3,
        minimum_switch_margin=0.05,
    )
    assert assigned(report, 122) == {"P07": "right", "P10": "left"}
    assert any(row.identity_transfer for row in report.frames[2].assignments)


def test_cannot_link_and_appearance_conflict_do_not_update_memory() -> None:
    frames = [
        FrameOwnershipInput(
            130,
            (
                identity(
                    "P02",
                    20,
                    appearance=0,
                    previous_instance="old",
                    cannot_link=("blocked",),
                ),
            ),
            (
                instance("blocked", 22, appearance=0),
                instance("stranger", 24, appearance=1),
            ),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    decision = report.frames[0].assignments[0]
    assert decision.instance_id is None
    assert decision.memory_update_allowed is False
    assert report.memory_updated_on_conflict == 0


def test_identities_are_not_forced_just_to_fill_the_roster() -> None:
    identities = tuple(identity(f"P{index:02d}", 20.0 * index, appearance=0) for index in range(1, 11))
    people = tuple(instance(f"p{index}", 20.0 * index, appearance=0) for index in range(1, 8))
    frames = [FrameOwnershipInput(140, identities, people)]
    report = solve_window_joint_anonymous_ownership(frames)
    assert report.assigned_decisions == 7
    assert report.dormant_decisions == 3
    assert report.forced_assignment == 0


def test_far_identity_goes_dormant_instead_of_stealing_a_neighbor() -> None:
    frames = [
        FrameOwnershipInput(
            150,
            (
                identity("near", 20, appearance=0, previous_instance="a"),
                identity("far", 400, appearance=1, previous_instance="gone"),
            ),
            (instance("a", 22, appearance=0),),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    assert assigned(report, 150) == {"near": "a", "far": None}
    assert statuses(report, 150)["far"] == "dormant"


def test_tracker_consistency_is_reported_separately_from_physical_identity() -> None:
    frames = [
        FrameOwnershipInput(
            160,
            (identity("P05", 20, appearance=0, previous_instance="a", tracker=5),),
            (instance("a", 22, appearance=0, tracker=3),),
        )
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    assert assigned(report, 160) == {"P05": "a"}
    assert report.tracker_consistency_conflicts == 1
    assert report.physical_identity_claimed is False
    assert report.physical_owner_review is None
    assert report.identity_assignment_allowed is False


def test_complete_window_coverage_is_required_for_materialization() -> None:
    identities = (identity("P01", 20),)
    frames = [
        FrameOwnershipInput(90, identities, (instance("a", 20),)),
        FrameOwnershipInput(91, identities, (instance("a", 21),)),
    ]
    report = solve_window_joint_anonymous_ownership(frames)
    require_complete_window_decisions(report, frame_start=90, frame_end=91, identity_ids=("P01",))
    try:
        require_complete_window_decisions(report, frame_start=90, frame_end=177, identity_ids=("P01",))
    except ValueError as error:
        assert "incomplete materialization window" in str(error)
    else:
        raise AssertionError("truncated F171-F177 coverage must fail closed")


def test_shuffled_input_is_deterministic() -> None:
    left = (
        FrameOwnershipInput(
            170,
            (identity("P02", 80, appearance=1), identity("P01", 20, appearance=0)),
            (instance("b", 82, appearance=1), instance("a", 22, appearance=0)),
        ),
    )
    right = (
        FrameOwnershipInput(
            170,
            (identity("P01", 20, appearance=0), identity("P02", 80, appearance=1)),
            (instance("a", 22, appearance=0), instance("b", 82, appearance=1)),
        ),
    )
    first = solve_window_joint_anonymous_ownership(left)
    second = solve_window_joint_anonymous_ownership(right)
    assert assigned(first, 170) == assigned(second, 170) == {"P01": "a", "P02": "b"}
