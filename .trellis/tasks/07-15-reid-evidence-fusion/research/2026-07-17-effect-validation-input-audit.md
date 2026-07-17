# Effect-validation input audit — 2026-07-17

## Finding

The R7 pair benchmark and the existing tracking GT do not share a source-video
crop space.

- R7 A3 training/evaluation crops come from the three live shots of
  `cba_test3` (frames 25–488, 905–1410 and 1608–2101).
- The fixed TrackEval screening clips come from `cba_test1.mov`: clip1
  1038–1137, clip2 384–483 and clip3 1918–2017.
- Therefore no existing A3 masked crop can be claimed as a mapped appearance
  observation for the fixed tracking GT. The direct mapping coverage is zero by
  source contract, even if numeric frame or tracker IDs happen to overlap.

## Decision

Do not evaluate A3 on raw bbox crops and do not join artifacts by numeric IDs.
Regenerate SAM masks and quality-gated masked crops for the three fixed
`cba_test1` windows, checksum-bind the source video and tracks, and require at
least 95% unambiguous eligible-tracklet coverage before opening A/B metrics.
The window files also omit `court_region`. The adapter must leave the region
`unknown`; Kali court projection must enrich it before the unchanged SAM
`inside` filter runs. Allowing `unknown` or blindly relabeling it as `inside`
would change the R7 crop contract and cannot satisfy the coverage gate.

The tracking comparison must report three variants: raw OccluBoost, the current
conservative offline association without appearance, and the identical
association with A3 appearance enabled.
