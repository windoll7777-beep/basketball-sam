"""Compatibility checks for legacy and enriched identity overlay rows."""

from __future__ import annotations

from overlay_tracks import PLAYER_PALETTE, color_for


def test_legacy_player_without_identity_metadata_keeps_id_palette() -> None:
    assert color_for(7, "player") == PLAYER_PALETTE[7 % len(PLAYER_PALETTE)]


def test_pending_identity_is_grey_even_when_team_is_known() -> None:
    assert color_for(7, "player", "A", "pending") == (140, 140, 140)


def test_assigned_identity_keeps_team_colour() -> None:
    assert color_for(7, "player", "A", "auto_number") == (0, 0, 255)
    assert color_for(8, "player", "B", "manual_lock") == (255, 128, 0)
