from hold_merge_policy import (
    decide_held_box,
    decide_unlinked_identity,
    is_merged_box,
    nearest_unclaimed_tracklet,
    split_inflated_box,
)


REF = (500.0, 270.0, 556.0, 470.0)


def test_small_growth_is_not_a_merge() -> None:
    current = (500.0, 270.0, 570.0, 470.0)
    assert is_merged_box(REF, current) is False
    assert decide_held_box("P01", current, REF).status == "held"


def test_wide_cover_is_split_instead_of_kept_as_one_person() -> None:
    current = (490.0, 270.0, 590.0, 470.0)
    assert is_merged_box(REF, current) is True
    kept, extra = split_inflated_box(REF, current)
    assert kept[2] - kept[0] == 56
    assert extra is not None
    decision = decide_held_box("P01", current, REF)
    assert decision.status == "split_keep"
    assert decision.bbox == kept


def test_two_player_centers_force_pending() -> None:
    current = (490.0, 270.0, 590.0, 470.0)
    tracklets = ((19, (500.0, 280.0, 550.0, 460.0)), (22, (560.0, 280.0, 600.0, 450.0)))
    decision = decide_held_box("P01", current, REF, tracklets=tracklets)
    assert decision.status == "pending_merge"
    assert decision.bbox is None


def test_unlinked_identity_uses_merge_leftover_when_nearby() -> None:
    extra = (556.0, 270.0, 590.0, 470.0)
    last = (513.0, 278.0, 561.0, 454.0)
    decision = decide_unlinked_identity("P03", last, extra, (), set())
    assert decision.status == "pending_from_split"
    assert decision.bbox == extra


def test_unlinked_identity_does_not_steal_a_claimed_tracklet() -> None:
    last = (513.0, 278.0, 561.0, 454.0)
    tracklets = ((19, (500.0, 290.0, 560.0, 470.0)), (22, (800.0, 300.0, 860.0, 480.0)))
    decision = decide_unlinked_identity("P03", last, None, tracklets, {19})
    assert decision.bbox is None
    assert decision.status == "pending"


def test_unlinked_identity_can_take_a_nearby_free_tracklet() -> None:
    last = (513.0, 278.0, 561.0, 454.0)
    tracklets = ((22, (520.0, 260.0, 580.0, 430.0)),)
    chosen = nearest_unclaimed_tracklet(last, tracklets, set())
    assert chosen is not None and chosen[0] == 22
    decision = decide_unlinked_identity("P03", last, None, tracklets, set())
    assert decision.status == "pending_tracker_fallback"
    assert decision.bbox == chosen[1]
