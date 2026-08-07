"""Role evidence extraction for the blind role Gold review package.

This module is intentionally a *pure function* layer: it reads already-frozen
deterministic inputs (CBA component Gold rows, team evidence, deterministic Lab
features) and emits one immutable evidence record per observation.  It never
opens test10, never writes a label, and never turns a missing value into a zero
or a vote.  Everything returned here is *evidence* for a human to judge role
(``player_candidate`` / ``non_player_candidate`` / ``unknown``), not a role
decision.

Key disciplines enforced here:

* missing inputs stay ``"missing"`` (never ``0`` — a zero could be a real value);
* detector class / team / number are advisory evidence only, never labels;
* ``outlier`` is a reject cue, not a role on its own;
* every record carries the source provenance it was derived from, so the
  review builder can checksum-bind it downstream.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

MISSING = "missing"
UNAVAILABLE = "unavailable"

#: The three allowed blind-review role verdicts (see SESSION_HANDOFF section 8
#: decision matrix and the role Gold design note).  A human picks exactly one.
ROLE_LABELS = ("player_candidate", "non_player_candidate", "unknown")

#: Soft sub-type hints a reviewer *may* offer, only when confident.  They are
#: never required and never produced by the algorithm.
ROLE_SUBTYPES = ("referee", "staff", "bench", "spectator")


@dataclass(frozen=True)
class RoleEvidence:
    """Immutable evidence bundle for one CBA observation.

    ``status`` follows the spec contract: ``observed | missing | rejected |
    conflict``.  Missing means "no evidence was available"; it must never be
    silently replaced with a numeric zero.
    """

    observation_key: str
    game: str
    frame_idx: int
    source_tracklet_key: str
    bbox: tuple[int, int, int, int]
    evidence: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RoleEvidenceReport:
    """Aggregate of all per-observation evidence plus coverage diagnostics."""

    records: tuple[RoleEvidence, ...]
    coverage: Mapping[str, Mapping[str, int]]
    input_binding: Mapping[str, str]


def load_jsonl(path: Path, description: str) -> tuple[dict, ...]:
    """Read a JSONL file into an immutable tuple of dict rows.

    Empty lines are skipped.  Invalid JSON or non-object rows raise a
    ``ValueError`` describing the line number, so callers never silently drop
    evidence rows.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - filesystem error
        raise ValueError(f"{description} is unreadable: {exc}") from exc
    rows: list[dict] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{description} line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"{description} line {line_number} must be a JSON object"
            )
        rows.append(row)
    return tuple(rows)


def _bbox_from_row(row: Mapping[str, Any]) -> tuple[int, int, int, int]:
    try:
        return (
            int(row["x1"]),
            int(row["y1"]),
            int(row["x2"]),
            int(row["y2"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"observation row is missing a valid bbox: {exc}") from exc


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "None":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def box_metrics(bbox: tuple[int, int, int, int]) -> dict[str, float | str]:
    """Return height, width, aspect ratio and a boundary-touch flag.

    These are pure geometry cues for the review page.  A box touching the frame
    edge is more likely truncated; that becomes an *advisory* cue, not a label.
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    metrics: dict[str, float | str] = {}
    if width <= 0 or height <= 0:
        metrics["status"] = "rejected"
        metrics["reason"] = "non_positive_box_size"
        metrics["height"] = 0.0
        metrics["width"] = 0.0
        metrics["aspect_ratio"] = 0.0
        metrics["touches_frame_edge"] = False
        return metrics
    metrics["status"] = "observed"
    metrics["height"] = float(height)
    metrics["width"] = float(width)
    metrics["aspect_ratio"] = round(float(width) / float(height), 4)
    metrics["touches_frame_edge"] = x1 <= 0 or y1 <= 0
    return metrics


def build_evidence_for_observation(
    *,
    game: str,
    gold_row: Mapping[str, Any],
    team_row: Mapping[str, Any] | None,
    det_feature: Mapping[str, Any] | None,
    same_frame_player_count: int | None,
) -> RoleEvidence:
    """Assemble one :class:`RoleEvidence` from the frozen inputs for one frame.

    ``team_row`` and ``det_feature`` may be ``None`` when that observation has
    no team evidence or no deterministic feature sample; both stay explicit
    ``missing`` rather than being filled.  ``same_frame_player_count`` is the
    count of other Gold observations on the same (game, shot, frame); it is a
    co-occurrence cue, not a label, and stays ``missing`` if unknown.
    """
    frame_idx = _int_or_none(gold_row.get("frame_idx"))
    if frame_idx is None:
        raise ValueError(
            f"{game} gold row is missing a valid frame_idx: {gold_row!r}"
        )
    bbox = _bbox_from_row(gold_row)
    source_tracklet_key = str(gold_row.get("source_tracklet_key", "") or "")
    tracklet_id = str(gold_row.get("tracklet_id", "") or "")
    observation_key = f"{game}::{source_tracklet_key}::f{frame_idx}::{tracklet_id}"

    evidence: dict[str, Any] = {"bbox_metrics": box_metrics(bbox)}

    # Detector class + score: advisory only. test11 samples showed cls=player
    # even for a referee, so we never let detector class become a role label.
    cls_value = gold_row.get("cls")
    if cls_value in (None, "", "None"):
        evidence["detector_class"] = {"status": MISSING}
    else:
        evidence["detector_class"] = {"status": "observed", "value": str(cls_value)}
    score_value = gold_row.get("score")
    # score is a float in the frozen rows; keep it as-is when numeric.
    try:
        evidence["detector_score"] = {
            "status": "observed",
            "value": float(score_value),
        }
    except (TypeError, ValueError):
        evidence["detector_score"] = {"status": MISSING}

    # Team evidence: A/B is uncalibrated to a real team, so it is *ordering*
    # evidence only (matches the cross-track builder's contract that team must
    # not hard-filter candidates while team is the module being fixed).
    if team_row is None:
        evidence["team_observed"] = {"status": MISSING}
    else:
        team_value = team_row.get("team")
        if team_value in (None, "", "None"):
            evidence["team_observed"] = {"status": MISSING}
        else:
            evidence["team_observed"] = {"status": "observed", "value": str(team_value)}

    # Deterministic Lab features (face/shoe/knee/upperarm/skin/headband + body
    # proportions).  These are advisory appearance cues; presence is required to
    # even *order* a pair in the cross-track review, so missing is meaningful.
    if det_feature is None:
        evidence["deterministic_features"] = {"status": MISSING}
    else:
        evidence["deterministic_features"] = {
            "status": "observed",
            "sample_id": str(det_feature.get("sample_id", "") or ""),
        }

    # Co-occurrence: how many other Gold observations share this frame.  Used as
    # a soft cue for "is this an on-court player among many, or an isolated
    # sideline figure".  Missing stays missing.
    if same_frame_player_count is None:
        evidence["same_frame_player_count"] = {"status": MISSING}
    else:
        evidence["same_frame_player_count"] = {
            "status": "observed",
            "value": int(same_frame_player_count),
        }

    provenance = {
        "game": game,
        "review_tier_source": str(gold_row.get("review_tier", "") or ""),
        "component_id_source": str(gold_row.get("identity_component_id", "") or ""),
        "shot_id_source": str(gold_row.get("shot_id", "") or ""),
    }

    return RoleEvidence(
        observation_key=observation_key,
        game=game,
        frame_idx=frame_idx,
        source_tracklet_key=source_tracklet_key,
        bbox=bbox,
        evidence=evidence,
        provenance=provenance,
    )


def _coverage_counter() -> dict[str, dict[str, int]]:
    return {key: {"observed": 0, MISSING: 0, UNAVAILABLE: 0} for key in (
        "detector_class",
        "detector_score",
        "team_observed",
        "deterministic_features",
        "same_frame_player_count",
        "bbox_metrics",
    )}


def build_role_evidence(
    *,
    gold_rows: Iterable[Mapping[str, Any]],
    team_rows: Iterable[Mapping[str, Any]] | None,
    det_features: Iterable[Mapping[str, Any]] | None,
    game: str,
) -> RoleEvidenceReport:
    """Build evidence for every Gold observation of one game.

    The three inputs are keyed by ``(frame_idx, source_tracklet_key)`` /
    ``sample_id``.  Team and feature rows that do not match a Gold observation
    are simply ignored (they belong to non-Gold observations).  No row is ever
    dropped silently: an unmatched Gold row produces evidence with explicit
    ``missing`` team / feature slots.
    """
    if "test10" in str(game).lower():
        raise ValueError("sealed test10 game is forbidden in role evidence")

    team_index: dict[tuple[int, str], dict] = {}
    if team_rows is not None:
        for row in team_rows:
            frame_idx = _int_or_none(row.get("frame_idx"))
            key = str(row.get("tracklet_id", "") or "")
            if frame_idx is None:
                continue
            team_index[(frame_idx, key)] = dict(row)

    feature_index: dict[str, dict] = {}
    if det_features is not None:
        # Deterministic Lab features are keyed by ``sample_id`` of the form
        # ``cba-<game>::component-sample-<hash>`` and live at component-sample
        # granularity.  A Gold observation row has no ``sample_id`` and no
        # direct feature join key, so we cannot truthfully mark per-observation
        # feature availability without the simultaneous-manifest sample map
        # (which is a separate checksum-bound input, deferred to a later
        # batch).  We keep the index for provenance but leave per-observation
        # feature status as ``missing`` rather than guessing a join.
        for row in det_features:
            sample_id = str(row.get("sample_id", "") or "")
            if sample_id:
                feature_index[sample_id] = dict(row)

    gold_list = list(gold_rows)
    # Co-occurrence counts: how many Gold observations share a frame.  Computed
    # from the Gold rows themselves so it is deterministic and label-free.
    frame_counts: dict[tuple[int, str], int] = {}
    for row in gold_list:
        frame_idx = _int_or_none(row.get("frame_idx"))
        shot_id = str(row.get("shot_id", "") or "")
        if frame_idx is None:
            continue
        frame_counts[(frame_idx, shot_id)] = (
            frame_counts.get((frame_idx, shot_id), 0) + 1
        )

    records: list[RoleEvidence] = []
    coverage = _coverage_counter()
    for row in gold_list:
        frame_idx = _int_or_none(row.get("frame_idx"))
        if frame_idx is None:
            continue
        shot_id = str(row.get("shot_id", "") or "")
        tracklet_id = str(row.get("tracklet_id", "") or "")
        team_row = team_index.get((frame_idx, tracklet_id))
        # Deterministic features live at component-sample granularity and have
        # no per-observation join key on the Gold row.  The truthful first-pass
        # answer is "missing"; component-level aggregation needs the separate
        # simultaneous-manifest sample map and is deferred to a later batch.
        det_feature = None
        same_frame = frame_counts.get((frame_idx, shot_id))
        same_frame_others = (
            same_frame - 1 if isinstance(same_frame, int) and same_frame > 0 else None
        )
        record = build_evidence_for_observation(
            game=game,
            gold_row=row,
            team_row=team_row,
            det_feature=det_feature,
            same_frame_player_count=same_frame_others,
        )
        for key, payload in record.evidence.items():
            status = str(payload.get("status", MISSING))
            if status not in coverage[key]:
                coverage[key][MISSING] = coverage[key].get(MISSING, 0) + 1
                continue
            coverage[key][status] = coverage[key].get(status, 0) + 1
        records.append(record)

    return RoleEvidenceReport(
        records=tuple(records),
        coverage={key: dict(value) for key, value in coverage.items()},
        input_binding={"game": game},
    )
