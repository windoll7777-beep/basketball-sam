# R8 SAM-mask coverage recovery (2026-07-18)

## Decision

**No-Go remains.** Mask-aware contamination evidence substantially improves
coverage, but the frozen 95% gate is still not met: 49/54 eligible tracklets,
or 90.7%. No A3 embeddings, association results or TrackEval identity metrics
were opened for this recovery pass.

Implementation was frozen in commit `5af9a2a` before measuring the fixed clips.
Production and R7 defaults remain unchanged.

## Why the first gate over-rejected

The R7 gate used detector-bbox intersection-over-area as a proxy for crop
contamination. In crowded basketball frames, two player boxes often overlap
even when SAM separates their visible pixels. This caused most of the missing
clip2 tracklets to be labelled `multi_person` on every available frame.

The recovery pass keeps the same SAM weights, box prompts, masked-crop
geometry, court-region restriction and per-sample quality thresholds. It
changes only two opt-in decisions:

1. Align target and neighbouring SAM masks in source-frame coordinates and use
   mask intersection divided by target-mask area. If a neighbour has no mask,
   fall back to the old bbox IOA.
2. Preserve samples from a low tracklet-median SAM group and let the unchanged
   per-sample score/fill/component gate decide. The default whole-group drop
   remains unchanged outside this experiment.

Synthetic tests prove that overlapping boxes with separated masks are kept,
duplicate/leaking masks are rejected, non-overlapping masks have zero IOA and
mask/bbox shape mismatches fail closed.

## Fixed run

- Artifact root on `bb198`:
  `/home/d0ng/basketball-artifacts/reid-effect-r8/5af9a2a/`
- SAM weights SHA-256:
  `d0bb7f236400a49669ffdd1be617959a8b1d1065081789d7bbff88eded3a8071`
- Resource policy: one GPU job at a time; CPU helpers pinned to cores 0-3,
  nice 10 and single-threaded numerical libraries.
- EasyTier was not changed or restarted.

All three clips were regenerated with `group-score-policy=sample_gate`, then
classified with `overlap-mode=sam_mask` and the unchanged clean thresholds:
SAM score 0.80, mask fill 0.25, multi-person IOA 0.25, partial IOA 0.10 and
bbox outlier ratio 1.60.

| Clip | Eligible tracklets | First pass clean | Recovery clean | Coverage | Clean samples |
|---|---:|---:|---:|---:|---:|
| clip1 | 12 | 10 | 12 | 100.0% | 692 |
| clip2 | 26 | 15 | 25 | 96.2% | 681 |
| clip3 | 16 | not run | 12 | 75.0% | 518 |
| total | 54 | at most 41 | 49 | 90.7% | 1,891 |

Clip1 quality classification reproduced byte-identical output on rerun:

- `samples_quality.jsonl` SHA-256:
  `4709ef9827a55af6957ba1b66b33b04a7be94e06bc0e7e3fee5b48dcb012e5b9`
- `clean_samples.jsonl` SHA-256:
  `167d8c109f55f442bdaf7912b4c2762577b303bebca5ae665c2b1e36bf9d3efc`

The regenerated clip1 sample set contains every original sample byte-for-byte
plus the three previously group-dropped tracklet-98 samples.

## Remaining five tracklets

- clip2 `244`: two-frame tracklet, only one `inside` row; SAM rejected the
  inside sample before dataset emission. It was also one of the previously
  human-reviewed non-player tracks removed from clean GT. This fact is
  diagnostic only and was not used to change the coverage denominator.
- clip3 `215`: nine consistent inside rows and high SAM scores (0.84-0.91), but
  mask fill stays 0.16-0.18, below the unchanged 0.20 heavy-occlusion and 0.25
  clean thresholds. Recovering it would require changing crop geometry or the
  quality threshold.
- clip3 `305`: four-frame tracklet with only one inside row and SAM score 0.18;
  also a previously reviewed non-player track removed from clean GT.
- clip3 `341`: 27 of 28 rows are outside; the sole inside row has SAM score
  0.25 and mask overlap 0.43.
- clip3 `349`: three-frame tracklet; available samples remain low-score,
  multi-person or fragmented-mask cases.

At least three of these five would have to be admitted to pass 95%. Doing so
after seeing the result would require relaxing frozen thresholds, changing the
crop domain or redefining eligibility post hoc. This pass therefore stops
without A3 extraction or identity evaluation.

## Next implication

Mask-aware overlap is worth retaining as an evaluation option because it
recovers crowded-but-separated players without weakening leakage detection.
The remaining blocker is not bbox overlap: it is short/noisy tracklets and one
valid-looking tracklet whose person mask occupies too little of the frozen
crop. A future attempt needs a separately frozen crop-normalisation or
temporal-mask-propagation contract and independent validation data; it must not
be tuned on these five fixed-clip failures.
