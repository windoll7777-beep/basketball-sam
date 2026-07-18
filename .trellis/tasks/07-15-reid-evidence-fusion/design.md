# Design

## Scope and safety boundary

R8 is an evaluation-only integration of the R7 A3 checkpoint into the existing
offline conservative association. The checkpoint is not production-eligible:
its ImageNet initialization license is unresolved and its direct held-out ReID
test contains only seven pairs. R8 may generate metrics and review artifacts,
but must not change the production default or R8/R9 promotion state.

## Fixed inputs

- Tracking GT: `/tmp/cba_tracking_cycle/gt/v1_cleanmerge/` on `bb198`.
- Screening sequences: `clip1`, `clip2`, `clip3`, 100 frames each. Combined
  metrics are diagnostic only because tracker IDs reset between clips.
- Screening video contract: checksum-bind `clipN_clip_clean.mp4` to the
  corresponding frozen window. Read video with `clip_frame=0..99`; preserve
  the original `frame_idx` for GT and association timing.
- Detection/tracker baseline: the checksum-frozen Phase B OccluBoost outputs
  under `/tmp/cba_tracking_cycle/tracks/`.
- Current true-GT baseline, combined diagnostic: HOTA 49.55, AssA 29.85,
  IDF1 43.14, IDsw 51. Promotion uses per-clip comparisons.
- A3 checkpoint:
  `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/a3-temporal-w01-07c1e6f/checkpoint-best.pt`,
  SHA-256 `59a05f4351f9b6ef7616914a0f7aa470949f449b800920b88c6401352731c95e`.
- A3 validation-selected same-identity threshold: `0.6818079352378845`.

All generated run manifests checksum-bind these inputs and record the Git
commit, runtime, sequence list, feature coverage, and frozen association
parameters.

## A/B contract

The A/B changes only appearance evidence.

- A: existing OccluBoost plus the current conservative association with
  appearance disabled.
- B: identical detections, tracklets, team/court/motion evidence, reciprocal
  best rule, threshold and margin; only A3 appearance is enabled.
- Existing `ASSOC_W_APP=0.6` is frozen before the held-out comparison. No clip
  GT may tune it.
- Appearance can raise cost or mark a candidate uncertain; it must not bypass
  team, overlap, velocity, time-order, reciprocal-best, confidence or margin
  gates.
- Only samples allowed to update appearance by the R2 quality gate may enter a
  tracklet prototype. Missing appearance falls back to A exactly.

## Coverage gate

The A3 training input uses SAM-masked crops. Before A/B, audit whether the
fixed three clips can reproduce the same crop contract and map each crop to one
association tracklet. If domain-consistent appearance covers less than 95% of
eligible tracklets or any mapping is ambiguous, stop with No-Go for the A3
integration; do not silently use raw bbox crops as a substitute.

The existing R7 masked-crop artifact is not checksum-bound to the three clean
clips and frozen HOTA boxes. Direct reuse is forbidden. R8 must first
regenerate the same SAM mask/crop contract for the three fixed clean clips
using the frozen OccluBoost boxes, then run the unchanged quality gate.
The frozen window payload does not contain `court_region`; the adapter must
leave it `unknown`, and the existing court projection must enrich it before
SAM extraction. Allowing `unknown` through the SAM filter or relabeling it
`inside` without projection is forbidden because R7 allowed only `inside`.

## Evidence output

For every candidate edge, write:

- hard-constraint result and rejection reason;
- motion/court cost, temporal-gap cost, A3 cosine and appearance cost;
- total cost, best and second-best costs, reciprocal-best state and margin;
- final `accepted`, `uncertain`, `different` or `rejected` decision.

The original tracklets remain immutable. Corrected/associated tracks, QA queue,
edge evidence and overlays are separate artifacts.

## Evaluation

1. Run a 100-frame smoke and confirm complete output, no cross-team merge and
   deterministic rerun.
2. Run three variants on all frozen clips: raw OccluBoost, A (conservative
   offline association without appearance), and B (the identical association
   with A3 appearance).
3. Report per-clip HOTA, AssA, IDF1, IDsw, precision and recall. Combined is
   shown separately and never decides promotion.
4. Report candidate/accepted/uncertain/rejected counts, false merges, missed
   merges and appearance coverage.
5. Produce before/after overlays and an event review sheet.

R8 passes only if false merges do not increase and either per-clip IDF1/AssA
improves by at least three points or IDsw decreases by at least 20%, with no
recall loss above two points and zero cross-team hard conflicts.

## R9 boundary

The current fixed identity GT covers 300 frames, not 500 frames or three games.
Passing R8 is only a screening result. R9 still requires a separately frozen
500-frame identity GT, a long continuous segment, and at least three games.

## Motion/category fallback experiment

The masked-crop coverage No-Go blocks the frozen appearance A/B, but it does
not block an evaluation-only motion/category experiment on the same fixed
detections and GT.

- Add opt-in BoxMOT `per_class=True` tracking with the explicit detector class
  count. The default remains off until fixed-GT evidence supports promotion.
- Compare identical detections and OccluBoost parameters with only class
  separation changed. ReID remains disabled for this A/B.
- Add an offline court-coordinate Kalman candidate model with state
  `[x, y, vx, vy]`, covariance propagation and Mahalanobis gating. It may rank
  or reject short-gap candidates but may not bypass time, team, overlap or
  velocity hard constraints.
- Missing court measurements fall back exactly to the existing pixel-motion
  baseline. Long gaps remain uncertain instead of being force-predicted.
- Freeze process noise, measurement noise and the chi-square gate using
  synthetic tests before opening TrackEval metrics.
- Frozen court-Kalman parameters are 25 fps, 75 cm measurement standard
  deviation, 600 cm/s initial velocity standard deviation, 600 cm/s^2 white
  acceleration standard deviation, and the 2-D 99% chi-square gate 9.21034.
  Candidate motion cost is `min(1, mahalanobis_sq / 9.21034)`. The Kalman
  branch is used only through the existing 25-frame extrapolation limit.
- Keep all changes evaluation-only. Production tracker construction and
  defaults are unchanged in this experiment.

## Coverage-recovery experiment

The first R8 crop pass showed that bbox IOA over-rejects crowded basketball
frames even when SAM produces separate instance masks. A separately versioned
coverage-recovery pass may change contamination evidence without substituting
raw bbox crops or changing the frozen appearance model.

- Keep the R7 defaults intact. Recovery is opt-in with
  `--overlap-mode sam_mask` and `--group-score-policy sample_gate`.
- Align each target and neighbouring SAM crop mask in source-frame
  coordinates. Use mask intersection divided by target-mask area at the
  unchanged 0.25 multi-person and 0.10 partial-overlap thresholds.
- If an overlapping neighbour has no usable SAM mask, fail closed to the old
  bbox IOA for that neighbour.
- A low tracklet-median SAM score no longer deletes every generated sample in
  recovery mode. Each sample must still pass the unchanged score 0.80, fill
  0.25, component, bbox-outlier and court-region gates.
- Freeze these rules with synthetic mask-separation/leakage tests before
  measuring fixed-clip coverage. Do not use identity GT or TrackEval metrics
  to tune them.
- Rerun all three clips with the same SAM weights and crop geometry. ReID A/B
  remains blocked unless at least 95% of eligible tracklets have one or more
  clean, unambiguously mapped masked crops.

## R8.1 reliable-prototype eligibility

R8.1 is a new, separately reported screening contract; it does not revise the
failed R8 49/54 result. The existing association code had already frozen five
observations as the minimum length for reliable team evidence before the R8
coverage failures were inspected. R8.1 applies the same minimum to appearance
prototype eligibility.

- A player tracklet is appearance-eligible only when it has at least five
  distinct `court_region=inside` frame observations. Outside and duplicate
  frames never count.
- The threshold is opt-in (`--min-inside-observations 5`); the R8/default
  value remains one.
- Clean samples belonging to shorter tracklets are ignored rather than
  extracted. Identity GT, removed-ID lists and TrackEval metrics are not read
  when constructing the eligible set.
- Missing appearance for an eligible tracklet still falls back exactly to the
  motion/team/court baseline. The 95% gate and all crop-quality thresholds are
  unchanged.
- Freeze the eligibility code and tests before computing the R8.1 coverage.
  If it passes, A3 extraction and association A/B may proceed, but results must
  be labelled R8.1 and cannot retroactively promote the original R8 contract.
