from build_occlusion_reacquisition_review import _select


def row(game: str, event: str, rank: int, score: float, relation: str = "unknown_or_outside") -> dict:
    return {"event_id": event, "game": game, "gold_relation": relation, "kpr_similarity": score, "rank": rank, "target_tracklet_id": rank}


def test_selection_is_per_game_unknown_and_deterministic() -> None:
    rows = [
        row("a", "a1", 1, 0.9), row("a", "a1", 2, 0.8),
        row("a", "a2", 1, 0.7), row("a", "a2", 2, 0.69),
        row("a", "a3", 1, 0.95, "same_identity"),
        row("b", "b1", 1, 0.6), row("b", "b1", 2, 0.2),
    ]
    selected = _select(rows, 1)
    assert [(item["game"], item["event_id"]) for item in selected] == [("a", "a1"), ("b", "b1")]
    assert all(item["gold_relation"] == "unknown_or_outside" for item in selected)
