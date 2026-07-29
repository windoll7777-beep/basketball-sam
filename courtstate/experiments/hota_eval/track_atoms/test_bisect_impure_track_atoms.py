from __future__ import annotations

import json
import tempfile
from pathlib import Path

from bisect_impure_track_atoms import build_bisection
from detect_track_atom_boundaries import sha256_file


def _write_fixture(root: Path, counts: dict[str, int]) -> tuple[Path, Path, Path]:
    tracklets = root / "localized_atom_tracklets.jsonl"
    rows = []
    next_frame = 1
    for key, count in counts.items():
        for offset in range(count):
            rows.append(
                {
                    "frame_idx": next_frame + offset,
                    "shot_id": 0,
                    "tracklet_id": len(rows) + 1,
                    "tracklet_key": key,
                    "track_atom_id": key,
                    "source_tracklet_key": "0:source",
                    "x1": 1,
                    "y1": 2,
                    "x2": 10,
                    "y2": 20,
                    "identity_eligible": False,
                }
            )
        next_frame += count + 3
    tracklets.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    source_manifest = root / "source_manifest.json"
    source_manifest.write_text(
        json.dumps(
            {
                "identity_eligible": False,
                "training_allowed": False,
                "outputs": {
                    "localized_atom_tracklets.jsonl": sha256_file(tracklets)
                },
            }
        ),
        encoding="utf-8",
    )
    review_manifest = root / "review_manifest.json"
    review_manifest.write_text(
        json.dumps(
            {
                "binding_sha256": "fixture-binding",
                "inputs": {
                    "tracklets": {
                        "path": str(tracklets),
                        "sha256": sha256_file(tracklets),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return tracklets, source_manifest, review_manifest


def _write_audit(
    root: Path,
    review_manifest: Path,
    counts: dict[str, int],
    labels: dict[str, str],
) -> Path:
    audit = root / "track_integrity_audit.json"
    audit.write_text(
        json.dumps(
            {
                "provisional_single_review": True,
                "training_allowed": False,
                "inputs": {
                    "package_manifest": {
                        "path": str(review_manifest),
                        "sha256": sha256_file(review_manifest),
                    }
                },
                "tracks": [
                    {
                        "tracklet_key": key,
                        "observation_count": count,
                        "label": labels[key],
                    }
                    for key, count in counts.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    return audit


def test_only_impure_atom_is_losslessly_bisected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counts = {"atom-pure": 2, "atom-impure": 5, "atom-uncertain": 4}
        labels = {
            "atom-pure": "pure_track",
            "atom-impure": "impure_track",
            "atom-uncertain": "uncertain",
        }
        tracklets, source_manifest, review_manifest = _write_fixture(root, counts)
        audit = _write_audit(root, review_manifest, counts, labels)
        manifest = build_bisection(
            tracklets, source_manifest, audit, root / "output"
        )
        assert manifest["summary"] == {
            "source_atoms": 3,
            "retained_pure_atoms": 1,
            "held_uncertain_atoms": 1,
            "impure_atoms": 1,
            "bisected_impure_atoms": 1,
            "unresolved_short_impure_atoms": 0,
            "child_atoms": 2,
            "child_observations": 5,
            "dropped_observations": 0,
        }
        assert [row["observation_count"] for row in manifest["children"]] == [2, 3]
        output_rows = [
            json.loads(line)
            for line in (root / "output" / "purity_bisection_tracklets.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(output_rows) == 5
        assert all(row["parent_track_atom_id"] == "atom-impure" for row in output_rows)
        assert all(row["identity_eligible"] is False for row in output_rows)


def test_short_impure_atom_remains_unresolved() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counts = {"atom-short": 3}
        tracklets, source_manifest, review_manifest = _write_fixture(root, counts)
        audit = _write_audit(
            root, review_manifest, counts, {"atom-short": "impure_track"}
        )
        manifest = build_bisection(
            tracklets, source_manifest, audit, root / "output"
        )
        assert manifest["summary"]["unresolved_short_impure_atoms"] == 1
        assert manifest["summary"]["child_observations"] == 0
        assert (root / "output" / "purity_bisection_tracklets.jsonl").read_text() == ""


def test_build_is_deterministic_and_rejects_unbound_audit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counts = {"atom-impure": 6}
        tracklets, source_manifest, review_manifest = _write_fixture(root, counts)
        audit = _write_audit(
            root, review_manifest, counts, {"atom-impure": "impure_track"}
        )
        build_bisection(tracklets, source_manifest, audit, root / "first")
        build_bisection(tracklets, source_manifest, audit, root / "second")
        for name in (
            "purity_bisection_tracklets.jsonl",
            "unresolved_impure_atoms.jsonl",
            "manifest.json",
        ):
            assert (root / "first" / name).read_bytes() == (
                root / "second" / name
            ).read_bytes()

        review_payload = json.loads(review_manifest.read_text(encoding="utf-8"))
        review_payload["inputs"]["tracklets"]["sha256"] = "0" * 64
        review_manifest.write_text(json.dumps(review_payload), encoding="utf-8")
        bad_audit = _write_audit(
            root, review_manifest, counts, {"atom-impure": "impure_track"}
        )
        try:
            build_bisection(tracklets, source_manifest, bad_audit, root / "bad")
        except ValueError as exc:
            assert "not bound" in str(exc)
        else:
            raise AssertionError("unbound purity audit should fail closed")


if __name__ == "__main__":
    test_only_impure_atom_is_losslessly_bisected()
    test_short_impure_atom_remains_unresolved()
    test_build_is_deterministic_and_rejects_unbound_audit()
    print("OK: 3 purity-guided bisection tests passed")
