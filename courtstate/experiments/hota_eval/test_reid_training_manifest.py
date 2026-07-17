"""Synthetic tests for the leak-safe ReID training manifest."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build_reid_training_manifest import build_manifest, choose_split_anchors
from validate_reid_training_manifest import validate_records


RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def sample(shot: int, tracklet: int, frame: int, team: str = "A") -> dict:
    sample_id = f"f{frame}_s{shot}_t{tracklet}"
    return {
        "sample_id": sample_id,
        "shot_id": shot,
        "source_tracklet_id": tracklet,
        "frame_idx": frame,
        "team_id": team,
        "masked_crop_path": f"samples/{sample_id}/masked.jpg",
        "appearance_update_allowed": True,
    }


def label(left: str, right: str, value: str) -> dict:
    return {"pair_id": f"{left}__{right}", "label": value, "validity": "player_pair"}


def build(samples: list[dict], identity_rows: list[dict], evaluation_rows: list[dict] | None = None):
    return build_manifest(
        samples,
        [(Path("identity.jsonl"), identity_rows)],
        [(Path("evaluation.jsonl"), evaluation_rows or [])],
        Path("/dataset"),
        198,
        RATIOS,
        64,
    )


def t_trusted_same_merges_without_split_leakage() -> None:
    samples = [
        sample(1, 1, 1), sample(1, 1, 2), sample(2, 1, 101), sample(2, 1, 102),
        sample(1, 2, 3), sample(1, 2, 4), sample(1, 3, 5), sample(1, 3, 6),
    ]
    identities, output_samples, _, _, details = build(samples, [label("1:1", "2:1", "same")])
    ids = {row["tracklet_key"]: row["identity_id"] for row in output_samples}
    splits = {row["identity_id"]: row["split"] for row in identities}
    assert ids["1:1"] == ids["2:1"]
    assert len({row["split"] for row in output_samples if row["identity_id"] == ids["1:1"]}) == 1
    assert set(splits.values()) == {"train", "validation", "test"}
    assert details["audit"]["accepted_samples"] == len(samples)


def t_validator_accepts_generated_contract() -> None:
    source_samples = [
        sample(1, 1, 1), sample(1, 1, 2), sample(1, 2, 3), sample(1, 2, 4),
        sample(1, 3, 5), sample(1, 3, 6), sample(1, 4, 7), sample(1, 4, 8),
    ]
    identities, samples, negatives, pairs, details = build(source_samples, [])
    manifest = {"schema_version": 1, "git_commit": "abc123", **details}
    result = validate_records(manifest, identities, samples, negatives, pairs, check_image_files=False)
    assert result["accepted_samples"] == len(samples)
    assert result["splits"] == details["audit"]["splits"]


def t_evaluation_same_does_not_create_training_identity() -> None:
    samples = [sample(1, 1, 1), sample(1, 1, 2), sample(2, 1, 101), sample(2, 1, 102)]
    identities, _, _, pairs, _ = build(samples, [], [label("1:1", "2:1", "same")])
    assert len(identities) == 2
    assert pairs[0]["left_identity_id"] != pairs[0]["right_identity_id"]


def t_evaluation_anchors_keep_both_classes_in_heldout_splits() -> None:
    samples = [
        sample(1, tracklet, tracklet * 10 + offset)
        for tracklet in range(1, 10)
        for offset in (0, 1)
    ]
    evaluation_rows = [
        label("1:1", "1:2", "same"),
        label("1:2", "1:3", "different"),
        label("1:4", "1:5", "same"),
        label("1:5", "1:6", "different"),
        label("1:7", "1:8", "same"),
        label("1:8", "1:9", "different"),
    ]
    identities, _, _, pairs, details = build(samples, [], evaluation_rows)
    assert len(identities) == 9
    for split in ("validation", "test"):
        heldout_labels = {
            row["label"]
            for row in pairs
            if row["source_role"] == "evaluation" and row["status"] == "eligible" and row["split"] == split
        }
        assert heldout_labels == {"same", "different"}
        assert len(details["split_anchors"][split]["pair_ids"]) == 2


def t_split_anchors_prefer_small_sample_bundles() -> None:
    identities = [
        {"identity_id": identity_id, "sample_count": 500 if identity_id in {"a", "b"} else 1}
        for identity_id in "abcdefghz"
    ]
    edges = [
        {"pair_id": "big-same", "label": "same", "identity_ids": ["a"]},
        {"pair_id": "big-different", "label": "different", "identity_ids": ["a", "b"]},
        {"pair_id": "small-same-1", "label": "same", "identity_ids": ["c", "d"]},
        {"pair_id": "small-different-1", "label": "different", "identity_ids": ["d", "e"]},
        {"pair_id": "small-same-2", "label": "same", "identity_ids": ["f", "g"]},
        {"pair_id": "small-different-2", "label": "different", "identity_ids": ["g", "h"]},
    ]
    anchors = choose_split_anchors(
        identities,
        edges,
        seed=198,
        targets={"train": 700.0, "validation": 150.0, "test": 150.0},
    )
    anchored_ids = set(anchors["validation"]["identity_ids"] + anchors["test"]["identity_ids"])
    assert not anchored_ids & {"a", "b"}
    assert anchors["validation"]["sample_count"] <= 4
    assert anchors["test"]["sample_count"] <= 4


def t_identity_label_supersedes_evaluation_conflict() -> None:
    samples = [sample(1, 1, 1), sample(1, 1, 2), sample(2, 1, 101), sample(2, 1, 102)]
    identities, _, _, pairs, details = build(
        samples,
        [label("1:1", "2:1", "same")],
        [label("1:1", "2:1", "different")],
    )
    assert len(identities) == 1
    assert pairs[0]["label"] == "same" and pairs[0]["source_role"] == "identity"
    assert details["audit"]["superseded_label_conflicts"] == 1


def t_same_role_label_conflict_fails() -> None:
    samples = [sample(1, 1, 1), sample(1, 1, 2), sample(2, 1, 101), sample(2, 1, 102)]
    try:
        build_manifest(
            samples,
            [
                (Path("identity-a.jsonl"), [label("1:1", "2:1", "same")]),
                (Path("identity-b.jsonl"), [label("1:1", "2:1", "different")]),
            ],
            [],
            Path("/dataset"),
            198,
            RATIOS,
            64,
        )
    except ValueError as error:
        assert "conflicting identity labels" in str(error)
    else:
        raise AssertionError("same-role conflicts must fail the whole manifest")


def t_team_conflict_rejected() -> None:
    samples = [sample(1, 1, 1, "A"), sample(2, 1, 101, "B")]
    identities, _, _, _, details = build(samples, [label("1:1", "2:1", "same")])
    assert not identities
    assert any(reason.startswith("team_conflict=") for reason in details["rejected_identities"][0]["rejection_reasons"])


def t_same_frame_identity_conflict_rejected() -> None:
    samples = [sample(1, 1, 10), sample(1, 2, 10)]
    identities, _, _, _, details = build(samples, [label("1:1", "1:2", "same")])
    assert not identities
    assert any(reason.startswith("same_frame_conflict=") for reason in details["rejected_identities"][0]["rejection_reasons"])


def t_same_frame_same_team_hard_negative() -> None:
    samples = [
        sample(1, 1, 10), sample(1, 1, 11), sample(1, 2, 10), sample(1, 2, 11),
        sample(1, 3, 20), sample(1, 3, 21), sample(1, 4, 30), sample(1, 4, 31),
    ]
    _, output_samples, negatives, _, _ = build(samples, [])
    train_ids = {row["identity_id"] for row in output_samples if row["split"] == "train"}
    for row in negatives:
        assert row["left_identity_id"] in train_ids and row["right_identity_id"] in train_ids
        assert row["left_identity_id"] != row["right_identity_id"]


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("t_") and callable(value)]
    for test in tests:
        try:
            test()
            print(f"[OK] {test.__name__}", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {test.__name__}: {error}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
