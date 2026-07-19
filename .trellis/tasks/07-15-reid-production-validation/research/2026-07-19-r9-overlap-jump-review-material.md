# R9 overlap jump-event review material

Date: 2026-07-19

Status: event-level identity review package generated and checksum-verified;
human review not yet started. Identity accuracy metrics remain unopened.

## What changed

- Commit `e4faaf7` (`feat(tracking): list diagnostic overlap churn events`):
  `analyze_overlap_track_churn.py` now emits `diagnostic_events` with
  per-event `kind` / `shot_id` / `tracklet_id` / `frame_idx`, next to the
  existing aggregate proxies.
- Commit `51cbc82` (`feat(tracking): build overlap jump review package`):
  new `build_overlap_jump_review.py` turns `normalized_jump` events into an
  anonymous same/different/uncertain reviewer package that mirrors the R9
  blind-review conventions (24px padded crops with the box outlined,
  `review.html` + `review_items.jsonl` + `crops/`, per-file SHA-256 list,
  blind-leak assertion, localStorage namespaced by binding SHA).

## Verification of the event enumeration

The analyzer (at `e4faaf7`) was rerun on bb198 against the frozen inputs
`reid-online-occlusion-bcded51/historical-500/{a-motion,b-online-reid}.jsonl`
with unchanged defaults (overlap IoA 0.25, duplicate IoA 0.80, event window
3, jump height ratio 0.75). Every aggregate proxy is byte-identical to the
frozen historical analysis; only `diagnostic_events` was added:

- motion A: 65 events (33 `crowd_start`, 32 `crowd_end`), 0 jumps.
- online ReID B: 118 events (23 `crowd_start`, 22 `crowd_end`,
  73 `normalized_jump`).

Outputs: `reid-production-r9/e4faaf7/overlap-events/historical-500/{a,b}-overlap-churn.json`.

## Review package

Root: `/home/d0ng/basketball-artifacts/reid-production-r9/e4faaf7/overlap-events/historical-500/jump-review/`

- Binding SHA-256: `276402e3eca94433e0f6f7d37a23020ce01dca838623c8cf3082c38dd04c3f93`.
- Scope decision: only the 73 `normalized_jump` events (all from the online
  ReID B variant; motion A produced zero) are packaged. `crowd_start` /
  `crowd_end` events are fragmentation boundaries whose continuation question
  is already covered by the 100+100 continuation/rejection blind review, so
  they are excluded here and recorded under `excluded_kinds` in binding.json.
- 73 events packaged, 0 skipped; 427 crops; 429 files in
  `reviewer-package.sha256` (crops + review.html + review_items.jsonl);
  post-write per-file checksum verification passed; `stage.done` written.
- Each item shows up to 3 clean pre-jump frames (left) and up to 3 clean
  post-jump frames (right), scanned nearest-first with the analyzer's
  symmetric-IoA 0.25 crowding rule applied per row. When fewer than 3 clean
  rows exist within a 15-row scan, the nearest rows fill in and the item is
  flagged: 29 left sides and 17 right sides carry `fallback`, 79/427 crops
  are marked non-clean in `events.jsonl` (jumps concentrate in crowded paint
  stretches; reviewers should use `uncertain` when evidence is not decidable).
- The private `events.jsonl` keeps the full mapping (review_id ↔ kind, shot,
  tracklet, jump pair frames, per-crop frame/clean flag/SHA-256). The blind
  package passed the metadata-leak assertion (no tracklet/shot/frame/variant
  tokens, no coordinate-leaking filenames).

## Inputs and reproduction

- Video: `production-chain-500-nms07-interp2-20260714-141758/input-500.mp4`,
  SHA-256 `01d8c150fd6e16d95f9bf6de04df8224f43607b069da18cc8e4ed6e41906599f`
  (matches the frozen R9 dataset spec).
- Tracklets: `reid-online-occlusion-bcded51/historical-500/b-online-reid.jsonl`.
- Scripts: `reid-production-r9/e4faaf7/scripts/` (analyzer + builder, both at
  the committed revisions above; builder records its own file SHA-256 in
  binding.json).
- Command run on bb198 under `taskset -c 0-3 nice -n 10` with the existing
  `/home/d0ng/.venv` (OpenCV 4.13.0); GPU untouched. EasyTier flapped twice
  during the session; no network changes were made and no job was lost.

## Next

1. Human review of the 73 jump events (same/different/uncertain, with
   per-item seconds) — this yields the event-level identity GT called for in
   the R9 implement plan §5.
2. Human review of the outstanding 100+100 continuation/rejection package
   (`reid-production-r9/8e6c0d5/blind-review/reviewer-package/`).
3. After GT freeze: per-game HOTA/AssA/IDF1/IDsw and pair metrics, then the
   promotion-gate comparison against frozen motion A. Until then production
   remains motion-only and appearance stays evaluation-only.
