from __future__ import annotations

import numpy as np

from gate_human_player_seed import HumanSeedEvidence
from hold_identity_state_machine import (
    HoldFrameInput,
    HoldIdentityState,
    HoldPersonInstance,
    run_hold_identity_state_machine,
    step_hold_identity_frame,
)
from hold_window_identity_assignment import identity_lookup


BBox = tuple[float, float, float, float]


def _desc(peak: int) -> np.ndarray:
    value = np.zeros(16, dtype=np.float32)
    value[peak] = 1.0
    return value


def _player_seed(instance_id: str, box: BBox) -> HumanSeedEvidence:
    return HumanSeedEvidence(
        instance_id,
        "player",
        0.9,
        12,
        0.8,
        box,
        "in_court",
        False,
    )


def _board_seed(instance_id: str, box: BBox) -> HumanSeedEvidence:
    return HumanSeedEvidence(
        instance_id,
        "board",
        0.95,
        0,
        0.0,
        box,
        "boards",
        True,
    )


def _instance(
    instance_id: str,
    box: BBox,
    *,
    atom: str | None = None,
    displacement: float = 8.0,
    lifetime_displacement: float | None = None,
    appearance: int | None = 0,
    seed: HumanSeedEvidence | None = None,
) -> HoldPersonInstance:
    return HoldPersonInstance(
        instance_id,
        box,
        seed or _player_seed(instance_id, box),
        displacement,
        None if appearance is None else _desc(appearance),
        atom,
        lifetime_displacement,
        None if lifetime_displacement is None else 12,
    )


def _state(
    identity_id: str,
    box: BBox | None,
    *,
    frame: int | None = 150,
    appearance: int | None = 0,
    atom: str | None = None,
    status: str = "held",
) -> HoldIdentityState:
    return HoldIdentityState(
        identity_id,
        box,
        frame,
        None if appearance is None or box is None else _desc(appearance),
        atom,
        status,
        "seeded",
    )


def _scenario_windows() -> tuple[
    dict[str, tuple[str, ...]],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
    tuple[str, ...],
    dict[str, HumanSeedEvidence],
]:
    early = tuple(f"early-{index}" for index in range(1, 10))
    windows = {
        "early": early,
        "basket": ("basket-1", "basket-8", "basket-9"),
        "late1": ("late1-3", "late1-8"),
        "late2": ("late2-3", "late2-1", "late2-8"),
    }
    links = (
        ("early-9", "late1-3"),
        ("late1-3", "late2-3"),
        ("early-1", "basket-9"),
        ("basket-9", "late1-8"),
    )
    dummy = (10.0, 20.0, 40.0, 120.0)
    seeds = {atom: _player_seed(atom, dummy) for atoms in windows.values() for atom in atoms}
    seeds["basket-8"] = _board_seed("basket-8", (420.0, 30.0, 540.0, 130.0))
    return windows, links, ("early", "basket", "late1", "late2"), ("early", "basket", "late1"), seeds


def test_p11_non_player_is_never_minted_or_drawn() -> None:
    windows, links, order, mint, seeds = _scenario_windows()
    board = (420.0, 30.0, 540.0, 130.0)
    report = run_hold_identity_state_machine(
        windows,
        links,
        window_order=order,
        mint_new_identities_in=mint,
        atom_seeds=seeds,
        frames=(
            HoldFrameInput(
                116,
                "basket",
                (_instance("board", board, atom="basket-8", seed=seeds["basket-8"], appearance=None),),
            ),
        ),
    )
    lookup = identity_lookup(report.assignment)
    assert "basket-8" in report.rejected_atoms
    assert lookup.get("basket-8") is None
    assert "P11" not in report.minted_identities
    frame = report.frames[0]
    assert frame.rejected_non_player == 1
    assert frame.drawn_boxes == 0
    assert all(row.bbox is None for row in frame.identities)
    assert report.advisory_only is True
    assert report.identity_assignment_allowed is False
    assert report.physical_identity_claimed is False
    assert report.test10_opened is False


def test_p09_keeps_the_same_id_across_windows_and_is_not_p12() -> None:
    windows, links, order, mint, seeds = _scenario_windows()
    box = (180.0, 220.0, 240.0, 400.0)
    report = run_hold_identity_state_machine(
        windows,
        links,
        window_order=order,
        mint_new_identities_in=mint,
        atom_seeds=seeds,
        frames=(
            HoldFrameInput(
                182,
                "late1",
                (_instance("white", box, atom="late1-3", appearance=3),),
            ),
        ),
    )
    lookup = identity_lookup(report.assignment)
    assert lookup["early-9"] == "P09"
    assert lookup["late1-3"] == "P09"
    assert lookup["late2-3"] == "P09"
    assert lookup["late1-3"] != "P12"
    assert "P12" not in report.minted_identities
    drawn = [row for row in report.frames[0].identities if row.bbox is not None]
    assert len(drawn) == 1
    assert drawn[0].identity_id == "P09"
    assert drawn[0].bbox == box


def test_unlinked_late2_atoms_do_not_mint_p14_or_p15() -> None:
    windows, links, order, mint, seeds = _scenario_windows()
    report = run_hold_identity_state_machine(
        windows,
        links,
        window_order=order,
        mint_new_identities_in=mint,
        atom_seeds=seeds,
        frames=(
            HoldFrameInput(
                250,
                "late2",
                (
                    _instance("a", (40.0, 200.0, 90.0, 360.0), atom="late2-1", appearance=4),
                    _instance("b", (700.0, 180.0, 760.0, 340.0), atom="late2-8", appearance=5),
                ),
            ),
        ),
    )
    lookup = identity_lookup(report.assignment)
    assert lookup["late2-1"] is None
    assert lookup["late2-8"] is None
    assert report.pending_unlinked_atoms == ("late2-1", "late2-8")
    assert "P14" not in report.minted_identities
    assert "P15" not in report.minted_identities
    assert {row.identity_id for row in report.frames[0].identities if row.bbox is not None} <= {"P09"}


def test_merged_p01_p03_do_not_dual_occupy() -> None:
    merged = (410.0, 270.0, 590.0, 470.0)
    p01 = _state("P01", (500.0, 270.0, 556.0, 470.0), appearance=8, atom="late1-8")
    p03 = _state("P03", (420.0, 290.0, 485.0, 465.0), appearance=0, atom="basket-1")
    result = step_hold_identity_frame(
        (p01, p03),
        HoldFrameInput(
            171,
            "basket",
            (_instance("cluster", merged, atom="late1-8", appearance=8),),
        ),
    )
    assert result.collision_count == 0
    assigned = [row for row in result.identities if row.bbox is not None]
    assert len(assigned) <= 1
    assert {row.status for row in result.identities if row.bbox is None} >= {"pending_merge"}
    assert sum(row.identity_id == identity and row.bbox == merged for identity in ("P01", "P03") for row in result.identities) <= 1


def test_pair_reacquires_only_after_two_separate_people() -> None:
    merged = (490.0, 270.0, 590.0, 470.0)
    left_box, right_box = (410.0, 300.0, 475.0, 475.0), (505.0, 275.0, 560.0, 475.0)
    p03 = _state("P03", (420.0, 290.0, 485.0, 465.0), appearance=0, atom="basket-1")
    p01 = _state("P01", (500.0, 270.0, 555.0, 470.0), appearance=8, atom="late1-8")
    collapsed = step_hold_identity_frame(
        (p03, p01),
        HoldFrameInput(171, "basket", (_instance("cluster", merged, appearance=4),)),
    )
    assert all(row.bbox is None for row in collapsed.identities)

    still_together = step_hold_identity_frame(
        collapsed.identities,
        HoldFrameInput(
            175,
            "basket",
            (
                _instance("left", left_box, appearance=0),
                _instance("right", (412.0, 302.0, 478.0, 472.0), appearance=8),
            ),
        ),
    )
    assert all(row.bbox is None for row in still_together.identities)

    recovered = step_hold_identity_frame(
        collapsed.identities,
        HoldFrameInput(
            200,
            "late1",
            (
                _instance("left", left_box, appearance=0),
                _instance("right", right_box, appearance=8),
            ),
        ),
    )
    by_id = {row.identity_id: row for row in recovered.identities}
    assert by_id["P03"].status == "reacquired" and by_id["P03"].bbox == left_box
    assert by_id["P01"].status == "reacquired" and by_id["P01"].bbox == right_box
    assert recovered.collision_count == 0


def test_standing_still_this_frame_still_draws_a_live_person() -> None:
    box = (300.0, 240.0, 360.0, 420.0)
    identity = _state("P04", box, appearance=2, atom="early-4")
    result = step_hold_identity_frame(
        (identity,),
        HoldFrameInput(
            190,
            "late1",
            (
                _instance(
                    "live",
                    box,
                    atom="early-4",
                    displacement=0.0,
                    lifetime_displacement=40.0,
                    appearance=2,
                ),
            ),
        ),
    )
    assert result.drawn_boxes == 1
    assert result.identities[0].bbox == box
    assert result.identities[0].status == "held"


def test_lifetime_frozen_box_is_not_drawn() -> None:
    stuck = (300.0, 240.0, 360.0, 420.0)
    identity = _state("P04", stuck, appearance=2, atom="early-4")
    result = step_hold_identity_frame(
        (identity,),
        HoldFrameInput(
            190,
            "late1",
            (
                _instance(
                    "frozen",
                    stuck,
                    atom="early-4",
                    displacement=0.0,
                    lifetime_displacement=0.0,
                    appearance=2,
                ),
            ),
        ),
    )
    assert result.drawn_boxes == 0
    assert result.static_instances_rejected == 1
    assert result.identities[0].bbox is None
    assert result.identities[0].status == "pending"
    assert result.identities[0].reason == "static_or_unmoving_instance"


def test_missing_person_does_not_repaint_the_last_box() -> None:
    last = (300.0, 240.0, 360.0, 420.0)
    identity = _state("P04", last, appearance=2, atom="early-4")
    result = step_hold_identity_frame(
        (identity,),
        HoldFrameInput(191, "late1", ()),
    )
    assert result.drawn_boxes == 0
    assert result.identities[0].bbox is None
    assert result.identities[0].last_box == last


def test_three_unique_atoms_keep_boxes_even_if_last_boxes_touch() -> None:
    a = (180.0, 220.0, 250.0, 400.0)
    b = (240.0, 230.0, 310.0, 410.0)
    c = (300.0, 240.0, 370.0, 420.0)
    result = step_hold_identity_frame(
        (
            _state("P01", a, appearance=1, atom="early-1"),
            _state("P07", b, appearance=2, atom="early-6"),
            _state("P03", c, appearance=3, atom="early-2"),
        ),
        HoldFrameInput(
            100,
            "early",
            (
                _instance("a", a, atom="early-1", appearance=1),
                _instance("b", b, atom="early-6", appearance=2),
                _instance("c", c, atom="early-2", appearance=3),
            ),
        ),
    )
    drawn = {row.identity_id: row.bbox for row in result.identities if row.bbox is not None}
    assert drawn == {"P01": a, "P07": b, "P03": c}
    assert result.collision_count == 0


def test_nearby_players_do_not_blank_each_other() -> None:
    left = (200.0, 240.0, 260.0, 420.0)
    right = (268.0, 242.0, 328.0, 422.0)
    p07 = _state("P07", left, appearance=1, atom="late1-2")
    p01 = _state("P01", right, appearance=8, atom="late1-8")
    result = step_hold_identity_frame(
        (p07, p01),
        HoldFrameInput(
            180,
            "late1",
            (
                _instance("a", left, atom="late1-2", appearance=1),
                _instance("b", right, atom="late1-8", appearance=8),
            ),
        ),
    )
    by_id = {row.identity_id: row for row in result.identities}
    assert by_id["P07"].bbox == left
    assert by_id["P01"].bbox == right
    assert result.collision_count == 0
