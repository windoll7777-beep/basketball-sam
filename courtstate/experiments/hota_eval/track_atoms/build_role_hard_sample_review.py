"""Build a blind role review package from owner-preselected frame ranges.

This is path B / strategy 4a (research note 2026-08-07-role-hard-sample-...).
The owner watches the raw video and lists frame ranges that may contain
referees / sideline / staff.  The detector outputs no referee class, but it
does detect those people as ``cls=player`` boxes, so every production-tracklet
box inside an owner range — including the referee — becomes a blind review
crop.  The owner then blind-judges role on the crops, producing the non-player
negatives that the simultaneous-frames dry-run could not reach.

Reuses the role review template, the leak-free public/private split, the
checksum-binding discipline and the annotation-gate self-check.  test10 is
rejected anywhere it appears; production defaults are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from build_simple_atom_review import write_evidence_crop
from detect_track_atom_boundaries import sha256_file
from role_hard_sample_materialize import (
    HardSampleError,
    decode_frames,
    select_representative_picks,
)

TEMPLATE_PATH = Path(__file__).with_name("role_review_template.html")
LABELS = ("player_candidate", "non_player_candidate", "unknown")
COMPETITION = "CBA"


class HardSampleBuildError(RuntimeError):
    """A frozen input is invalid, incomplete, or has drifted."""


def _read_json(path: Path, description: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HardSampleBuildError(f"{description} unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise HardSampleBuildError(f"{description} root must be a JSON object")
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
        encoding="utf-8",
    )


def _reject_test10(value: object, description: str) -> None:
    if "test10" in str(value).lower():
        raise HardSampleBuildError(f"sealed test10 forbidden in {description}: {value}")


def _resolve(repo_root: Path, recorded: object, description: str) -> Path:
    if not isinstance(recorded, str) or not recorded:
        raise HardSampleBuildError(f"{description} path is missing")
    _reject_test10(recorded, description)
    path = Path(recorded)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _verify_binding(repo_root: Path, binding: object, description: str) -> tuple[Path, str]:
    if not isinstance(binding, dict):
        raise HardSampleBuildError(f"{description} binding is missing")
    path = _resolve(repo_root, binding.get("path"), description)
    expected = binding.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise HardSampleBuildError(f"{description} binding has no valid sha256")
    if not path.is_file() or sha256_file(path) != expected:
        raise HardSampleBuildError(f"{description} checksum mismatch: {path}")
    return path, expected


def _binding_sha256(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _quality_flag(source_frame: Path, bbox: tuple[int, int, int, int]) -> str:
    """Flag detector boxes that are probably not a real, visible person.

    Returns ``"ok"`` or ``"low_quality_candidate"``.  A box is low-quality when
    it is too small to show a recognisable person, or its pixels are too
    uniform (an empty patch / advert / crowd fragment the detector mistook for
    a player).  The exact numeric thresholds are kept private (not written to
    the public page) so they cannot leak box geometry.  We never drop the box
    — owner still sees it and can answer ``unknown``.
    """
    import cv2  # deferred

    x1, y1, x2, y2 = bbox
    height = y2 - y1
    if height < 60:
        return "low_quality_candidate"
    image = cv2.imread(str(source_frame))
    if image is None:
        return "low_quality_candidate"
    patch = image[max(0, y1):y2, max(0, x1):x2]
    if patch.size == 0:
        return "low_quality_candidate"
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 25.0:
        return "low_quality_candidate"
    return "ok"


def build_hard_sample_package(
    *,
    config_path: Path,
    repo_root: Path,
    output: Path,
    reviewer: str,
) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    reviewer = reviewer.strip()
    if not reviewer:
        raise HardSampleBuildError("reviewer is required")
    if not TEMPLATE_PATH.is_file():
        raise HardSampleBuildError(f"review template missing: {TEMPLATE_PATH}")
    config = _read_json(config_path, "hard sample config")
    if config.get("schema_version") != 1:
        raise HardSampleBuildError("config must be schema_version 1")
    if config.get("competition") != COMPETITION:
        raise HardSampleBuildError(f"config competition must be {COMPETITION}")
    if config.get("test10_opened") is not False:
        raise HardSampleBuildError("config must preserve test10_opened=false")
    if config.get("review_tier") != "owner_single_review":
        raise HardSampleBuildError("review_tier must be owner_single_review")
    if config.get("production_promotion_allowed") is not False:
        raise HardSampleBuildError("production_promotion_allowed must be false")

    template_sha = sha256_file(TEMPLATE_PATH)
    game_entries = config.get("games")
    if not isinstance(game_entries, list) or not game_entries:
        raise HardSampleBuildError("config games must be a non-empty array")

    output.mkdir(parents=True, exist_ok=False)
    frames_root = output / "source_frames"

    review_items: list[dict] = []
    private_rows: list[dict] = []
    game_bindings: list[dict] = []
    coverage: dict[str, dict[str, int]] = {}

    for entry in sorted(game_entries, key=lambda r: str(r.get("game"))):
        game = str(entry.get("game", ""))
        _reject_test10(game, "hard sample game")
        ranges_raw = entry.get("manual_frame_ranges")
        if not isinstance(ranges_raw, list) or not ranges_raw:
            raise HardSampleBuildError(f"{game} needs non-empty manual_frame_ranges")
        frame_ranges = [
            (int(span[0]), int(span[1])) for span in ranges_raw if isinstance(span, list)
        ]
        if len(frame_ranges) != len(ranges_raw):
            raise HardSampleBuildError(f"{game} frame ranges malformed")

        tracklet_path, tracklet_sha = _verify_binding(
            repo_root, entry.get("production_tracklets"), f"{game} production tracklets"
        )
        from role_hard_sample_materialize import _read_jsonl  # reuse loader

        tracklet_rows = list(_read_jsonl(tracklet_path, f"{game} production tracklets"))
        picks = select_representative_picks(
            tracklet_rows=tracklet_rows, game=game, frame_ranges=frame_ranges
        )
        if not picks:
            raise HardSampleBuildError(
                f"{game} frame ranges matched no tracklet observations"
            )
        video_path = _resolve(repo_root, entry.get("video"), f"{game} video")
        if not video_path.is_file():
            raise HardSampleBuildError(f"{game} video missing: {video_path}")

        work_dir = frames_root / game
        decoded = decode_frames(
            video_path=video_path,
            frame_indices=[p.frame_idx for p in picks],
            work_dir=work_dir,
        )

        for pick in picks:
            source_path, source_sha = decoded[pick.frame_idx]
            review_id = "rolehard-" + hashlib.sha256(
                f"{game}\x1f{pick.tracklet_id}\x1f{pick.frame_idx}\x1f{pick.frame_range}".encode()
            ).hexdigest()[:16]
            # crop path must NOT carry the game name — review_id is already a
            # globally unique hash, so a flat crops/<review_id>.jpg keeps the
            # public page free of any game identity leak.
            crop_relative = Path("crops") / f"{review_id}.jpg"
            row = {
                "frame_idx": pick.frame_idx,
                "x1": pick.bbox[0],
                "y1": pick.bbox[1],
                "x2": pick.bbox[2],
                "y2": pick.bbox[3],
            }
            write_evidence_crop(source_path, row, output / crop_relative, "subject", 1)
            # Quality gate: detector occasionally emits boxes that are not a
            # real person (crowd/advert fragments, score-area noise). We do not
            # drop them — that would hide detector errors — but we flag the
            # suspiciously small or content-poor ones so the owner can pick
            # `unknown` instead of guessing a role for an empty box.
            quality_flag = _quality_flag(source_path, pick.bbox)
            public_evidence = {
                "crop_path": crop_relative.as_posix(),
                "quality_flag": quality_flag,
                # NOTE: deliberately no game / tracklet / cls / team / frame / number.
            }
            review_items.append(
                {
                    "review_id": review_id,
                    "public_evidence": public_evidence,
                    "allowed_labels": list(LABELS),
                }
            )
            private_rows.append(
                {
                    "review_id": review_id,
                    "game": game,
                    "tracklet_id": pick.tracklet_id,
                    "frame_idx": pick.frame_idx,
                    "frame_range": list(pick.frame_range),
                    "bbox": list(pick.bbox),
                    # Relative to the package dir so the manifest is reproducible
                    # across differently-named output directories.
                    "source_frame_path": source_path.relative_to(output).as_posix(),
                    "source_frame_sha256": source_sha,
                    "crop_path": crop_relative.as_posix(),
                    "crop_sha256": sha256_file(output / crop_relative),
                }
            )
        coverage[game] = {
            "ranges": len(frame_ranges),
            "picks": len(picks),
        }
        game_bindings.append(
            {
                "game": game,
                "video": str(video_path),
                "video_sha256": sha256_file(video_path),
                "production_tracklets": str(tracklet_path),
                "production_tracklets_sha256": tracklet_sha,
                "manual_frame_ranges": [list(span) for span in frame_ranges],
            }
        )

    binding_sha = _binding_sha256(
        {
            "competition": COMPETITION,
            "review_tier": "owner_single_review",
            "template_sha256": template_sha,
            "games": game_bindings,
        }
    )

    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "__REVIEW_ITEMS_JSON__": json.dumps(
            review_items, ensure_ascii=False, separators=(",", ":")
        ).replace("</", "<\\/"),
        "__BINDING_JSON__": json.dumps(binding_sha),
        "__NAMESPACE_JSON__": json.dumps(binding_sha[:16]),
    }
    for marker, value in replacements.items():
        if marker not in html:
            raise HardSampleBuildError(f"template missing placeholder {marker}")
        html = html.replace(marker, value)

    review_items_path = output / "review_items.json"
    private_path = output / "private_manifest.jsonl"
    html_path = output / "index.html"
    manifest_path = output / "manifest.json"
    _write_json(review_items_path, review_items)
    _write_jsonl(private_path, private_rows)
    html_path.write_text(html, encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "competition": COMPETITION,
        "purpose": "blind role hard-sample review (owner-preselected frames)",
        "advisory_only": True,
        "gold_eligible": False,
        "candidate_only": True,
        "production_change_allowed": False,
        "production_promotion_allowed": False,
        "training_allowed": False,
        "unseen_claim": False,
        "test10_opened": False,
        "review_tier": "owner_single_review",
        "independent_dual_review": False,
        "reviewer": reviewer,
        "binding_sha256": binding_sha,
        "template_sha256": template_sha,
        "review_cases": len(review_items),
        "selection_policy": (
            "owner preselects frame ranges from raw video; one representative crop "
            "per (tracklet, range); role decided blind by owner, never by algorithm"
        ),
        "coverage": coverage,
        "inputs": {
            "config": {"path": str(config_path.resolve()), "sha256": sha256_file(config_path)},
            "games": game_bindings,
        },
        "outputs": {
            "review_items.json": sha256_file(review_items_path),
            "private_manifest.jsonl": sha256_file(private_path),
            "index.html": sha256_file(html_path),
        },
    }
    _write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_hard_sample_package(
        config_path=args.config,
        repo_root=args.repo_root,
        output=args.output,
        reviewer=args.reviewer,
    )
    json.dump(manifest, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
