from __future__ import annotations

import json
from pathlib import Path

from build_window_joint_ownership_inputs import (
    BootstrapOwner,
    build_window_joint_ownership_inputs,
    load_bootstrap_owners,
    registered_owners,
    reject_sealed_path,
    rejected_owners,
    require_instance_frames,
    seed_status_for_row,
    select_window_rows,
)
from window_joint_anonymous_ownership_solver import (
    require_complete_window_decisions,
    solve_window_joint_anonymous_ownership,
)


def row(frame: int, tracklet: int, x: float, cls: str = "player") -> dict:
    return {
        "frame_idx": frame,
        "tracklet_id": tracklet,
        "cls": cls,
        "score": 0.9,
        "x1": x,
        "y1": 10,
        "x2": x + 20,
        "y2": 90,
    }


def owners() -> tuple[BootstrapOwner, ...]:
    return (
        BootstrapOwner("P01", 1, 2, "registered_unique_tracker_owner"),
        BootstrapOwner("P08", 8, None, "pending_insufficient_unique_owner"),
        BootstrapOwner("P02", 2, 3, "registered_unique_tracker_owner"),
    )


def test_bootstrap_pending_seed_is_rejected_from_the_identity_pool() -> None:
    assert [row.identity_id for row in registered_owners(owners())] == ["P01", "P02"]
    assert [row.identity_id for row in rejected_owners(owners())] == ["P08"]


def test_player_rows_are_eligible_and_hoop_class_is_not() -> None:
    assert seed_status_for_row(row(90, 2, 20)) == "player_candidate"
    assert seed_status_for_row(row(90, 8, 400, cls="hoop")) == "non_player_or_unavailable"


def test_truncated_tracker_window_cannot_materialize_f90_f177() -> None:
    rows = tuple(row(frame, 2, 20) for frame in range(90, 171))
    try:
        require_instance_frames(rows, 90, 177)
    except ValueError as error:
        assert "incomplete materialization window" in str(error)
    else:
        raise AssertionError("F171-F177 tracker hole must fail closed")


def test_complete_tracker_window_keeps_all_identities_without_sam() -> None:
    rows = tuple(
        item
        for frame in range(90, 93)
        for item in (row(frame, 2, 20), row(frame, 3, 80), row(frame, 16, 200))
    )
    frames = build_window_joint_ownership_inputs(rows, owners(), frame_start=90, frame_end=92)
    assert [frame.frame_idx for frame in frames] == [90, 91, 92]
    assert {instance.instance_id for instance in frames[0].instances} == {"t2", "t3", "t16"}
    report = solve_window_joint_anonymous_ownership(frames)
    require_complete_window_decisions(report, frame_start=90, frame_end=92, identity_ids=("P01", "P02"))
    assert "P08" not in report.identities
    assert report.collision_count == 0
    assert report.physical_identity_claimed is False


def test_load_bootstrap_and_sealed_path(tmp_path: Path) -> None:
    payload = {
        "decisions": [
            {"sam_object_id": 1, "tracklet_id": 2, "status": "registered_unique_tracker_owner"},
            {"sam_object_id": 8, "tracklet_id": None, "status": "pending_insufficient_unique_owner"},
        ]
    }
    path = tmp_path / "bootstrap.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_bootstrap_owners(path)
    assert [row.identity_id for row in registered_owners(loaded)] == ["P01"]
    try:
        reject_sealed_path("/tmp/test10-input.mp4")
    except ValueError as error:
        assert "sealed" in str(error)
    else:
        raise AssertionError("test10 path must stay sealed")


def test_select_window_is_sorted_and_closed() -> None:
    rows = (row(91, 3, 8), row(90, 2, 1), row(177, 4, 3), row(178, 5, 4))
    selected = select_window_rows(rows, 90, 177)
    assert [(item["frame_idx"], item["tracklet_id"]) for item in selected] == [
        (90, 2),
        (91, 3),
        (177, 4),
    ]
