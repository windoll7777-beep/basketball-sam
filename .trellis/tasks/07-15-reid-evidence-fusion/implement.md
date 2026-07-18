# Implementation Plan

1. Freeze and audit inputs.
   - Verify `v1_cleanmerge`, OccluBoost tracks, A3 checkpoint and source video
     checksums on `bb198`.
   - Confirm the three per-clip baseline metrics by rerunning TrackEval.
   - Audit A3 crop/tracklet mapping and enforce the 95% coverage gate.
2. Add checkpoint-backed A3 extraction without changing the production path.
   - Reuse the isolated CUDA 12.1 runtime and OSNet preprocessing from R7.
   - Accept only quality-gated masked crops; write sample and tracklet feature
     manifests with checksums.
3. Make association evidence auditable.
   - Keep existing hard constraints and reciprocal-best semantics.
   - Emit structured component costs, best/second margin and decision reasons.
   - Add tests proving appearance cannot bypass a hard constraint and missing
     appearance exactly matches the baseline.
4. Run a deterministic 100-frame A/B smoke.
   - CPU remains limited to cores 0-3 and at most two workers; run only one GPU
     extractor at a time.
   - Refuse a second run directory and resume only from checksum-matching
     artifacts.
5. Run fixed three-clip A/B and TrackEval.
   - No parameter tuning after opening GT metrics.
   - Save per-clip and combined metrics, edge evidence, QA queue and overlays.
6. Review every changed merge plus at least 100 accepted/uncertain/rejected
   events when enough events exist.
7. Record Go, Conditional Go or No-Go. Do not modify production defaults unless
   R8 passes and the R7 license blocker is separately cleared.
8. Run the motion/category fallback after the appearance coverage No-Go.
   - Replay fixed detections with OccluBoost `per_class` off/on and ReID off.
   - Verify zero cross-class raw-ID continuity and deterministic reruns.
   - Add synthetic court-Kalman covariance/gating tests, then compare the
     existing constant-velocity association against the Kalman candidate.
   - Report per-clip metrics separately; do not use combined metrics for a
     promotion decision and do not change production defaults.

Result: completed on 2026-07-18. Both strict per-class tracking and the frozen
court-Kalman candidate are No-Go on the three fixed clips; see
`research/2026-07-18-motion-category-fallback.md`.

Coverage recovery result: completed on 2026-07-18. Mask-aware overlap improves
clean coverage to 49/54 (90.7%) but still misses the frozen 95% gate, so A3
identity A/B remains blocked. See
`research/2026-07-18-r8-coverage-recovery.md`.

R8.1 result: completed on 2026-07-18 under a separately versioned five-inside-
observation reliable-prototype contract. Coverage passes at 46/47 (97.87%) and
A3 prevents one incorrect clip2 merge, but gains remain below promotion
threshold. See `research/2026-07-18-r81-a3-ab.md`.

## Validation commands

- Association synthetic tests, including hard constraints and missing-feature
  fallback.
- Feature/crop mapping checksum and coverage validator.
- Deterministic rerun comparison for the 100-frame smoke.
- TrackEval on `clip1`, `clip2`, `clip3`, plus diagnostic `combined`.
- `git diff --check` and task context validation before each commit.

## Rollback points

- Coverage below 95% or ambiguous crop mapping: stop before A3 extraction.
- Any cross-team hard conflict or false-merge regression: keep A and record
  No-Go.
- SSH loss: remote work must remain detached/checkpointed; poll with short
  queries and never launch a duplicate process.
