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


def test_frozen_gate_selection_excludes_seen_events_and_stratifies() -> None:
    rows = [
        row("a", "seen", 1, 0.99), row("a", "seen", 2, 0.10),
        row("a", "both", 1, 0.90), row("a", "both", 2, 0.70),
        row("a", "one", 1, 0.80), row("a", "one", 2, 0.78),
        row("a", "neither", 1, 0.68), row("a", "neither", 2, 0.20),
    ]
    motion = {
        (event, 1): {"immediate_motion_score": 0.5, "team_relation": "same"}
        for event in ("both", "one", "neither", "seen")
    }
    policies = [
        {"minimum_kpr_similarity": 0.76, "minimum_top1_margin": 0.0, "maximum_motion_score": 99.0, "reject_opposite_team": True},
        {"minimum_kpr_similarity": 0.69, "minimum_top1_margin": 0.1, "maximum_motion_score": 1.0, "reject_opposite_team": False},
    ]
    selected = _select(rows, 3, excluded_events={"seen"}, motion=motion, policies=policies)
    assert [item["selection_gate_category"] for item in selected] == ["both", "neither", "one"]
    assert {item["event_id"] for item in selected} == {"both", "one", "neither"}
