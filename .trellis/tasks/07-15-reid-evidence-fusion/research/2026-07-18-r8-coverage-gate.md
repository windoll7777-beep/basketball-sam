# R8 appearance coverage gate — 2026-07-18

## Result

**No-Go before A3 extraction.** The unchanged R7 quality gate cannot reach
95% eligible-tracklet coverage on the frozen R8 screening inputs. Production
defaults remain unchanged, and no A3 association A/B metrics were opened.

## Input correction and court projection

The historical `cba_test1.mov` attribution was invalid: that checksum-frozen
file has 957 frames, while two frozen windows start at source frames 1038 and
1918. The authoritative inputs are the aligned 100-frame
`clipN_clip_clean.mp4` files, read by `clip_frame`; original `frame_idx` remains
the GT and association coordinate.

Commit `a7e0a0d` added the explicit frame-key contract. All three clips then
completed Kali projection with zero `unknown` rows:

| clip | rows | inside rows | outside rows | inside tracklets | total tracklets |
| --- | ---: | ---: | ---: | ---: | ---: |
| clip1 | 953 | 746 | 207 | 12 | 16 |
| clip2 | 945 | 825 | 120 | 26 | 27 |
| clip3 | 827 | 615 | 212 | 16 | 23 |

The earlier failed clip1 run is preserved under `court/clip1`; the corrected,
checksum-bound outputs are under `court-clean/a7e0a0d/clipN`.

## SAM and unchanged quality gate

Commit `9f30bb1` separated the clean-clip video coordinate from the preserved
association frame. SAM used the frozen base-plus weights with SHA-256
`d0bb7f236400a49669ffdd1be617959a8b1d1065081789d7bbff88eded3a8071`.
Only `court_region=inside` rows were eligible. The R7 quality thresholds were
unchanged: clean SAM score 0.80, clean fill 0.25, multi-person IOA 0.25,
partial-overlap IOA 0.10 and bbox outlier ratio 1.60.

| clip | eligible tracklets | clean-covered tracklets | coverage | clean samples |
| --- | ---: | ---: | ---: | ---: |
| clip1 | 12 | 10 | 83.3% | 385 |
| clip2 | 26 | 15 | 57.7% | 286 |

Missing clip1 groups: tracklets `98`, `312`.

Missing clip2 groups: tracklets `44`, `51`, `55`, `57`, `244`, `245`, `246`,
`273`, `274`, `276`, `286`.

Clip3 SAM was not started. Even assuming perfect clip3 coverage, the maximum
possible total is `(10 + 15 + 16) / 54 = 75.9%`, below the required 95%.
Continuing would consume GPU time without any possibility of passing the gate.

## Decision

- Stop before checkpoint embedding extraction, association B and TrackEval A/B.
- Do not substitute raw bbox crops, allow `unknown`, relax quality thresholds or
  tune on the fixed GT.
- Retain the court, SAM, quality, review and log artifacts under
  `/home/d0ng/basketball-artifacts/reid-effect-r8/6e19c24/` for audit.
- A future retry requires a separately designed coverage-recovery experiment;
  it is not part of this frozen R8 comparison.
