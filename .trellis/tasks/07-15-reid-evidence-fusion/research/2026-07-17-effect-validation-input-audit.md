# Effect-validation input audit — 2026-07-17

## Finding

The R7 pair benchmark and the existing tracking GT do not have a proven,
checksum-bound crop mapping.

- R7 A3 training/evaluation crops come from the three live shots of
  `cba_test3` (frames 25–488, 905–1410 and 1608–2101).
- The fixed TrackEval windows use source frame numbers 1038–1137, 384–483 and
  1918–2017, but the persistent aligned inputs are the three 100-frame
  `clipN_clip_clean.mp4` files paired by `clip_frame=0..99`.
- Existing A3 masked crops are not checksum-bound to those clean clips and
  frozen tracker boxes. Numeric frame or tracker-ID overlap is insufficient to
  claim an appearance observation for an association tracklet.

### 2026-07-18 correction

The earlier attribution of all fixed windows to `cba_test1.mov` was false.
The checksum-frozen historical `cba_test1.mov` has only 957 frames, so it
cannot contain source frames 1038 or 1918. All three persistent clean clips
have exactly 100 frames, and `verify_align.py` confirmed the frozen boxes for
stable IDs on frames 0/25/50/75/99. R8 court projection and crop extraction
must therefore read video by `clip_frame`, while preserving `frame_idx` for GT
and association timing.

## Decision

Do not evaluate A3 on raw bbox crops and do not join artifacts by numeric IDs.
Regenerate SAM masks and quality-gated masked crops for the three fixed clean
clips, checksum-bind each clean clip and its frozen tracks, and require at
least 95% unambiguous eligible-tracklet coverage before opening A/B metrics.
The window files also omit `court_region`. The adapter must leave the region
`unknown`; Kali court projection must enrich it before the unchanged SAM
`inside` filter runs. Allowing `unknown` or blindly relabeling it as `inside`
would change the R7 crop contract and cannot satisfy the coverage gate.

The tracking comparison must report three variants: raw OccluBoost, the current
conservative offline association without appearance, and the identical
association with A3 appearance enabled.
