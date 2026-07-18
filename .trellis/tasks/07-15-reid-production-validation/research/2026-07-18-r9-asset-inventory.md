# R9 asset inventory — 2026-07-18

## Decision

The available assets are sufficient to plan a three-game R9 validation, but
not sufficient to claim acceptance yet. The historical 500-frame input is a
usable checksum-frozen regression artifact. Two additional distinct games are
available for R9 parameter-frozen validation. `cba_test1.mov` has historical
detector/tracker use, while `testing.mp4` is the stronger fresh-domain test.
New identity GT is still required.

## Videos on bb198

| Role | Path | SHA-256 | Video metadata |
|---|---|---|---|
| regression 500 | `basketball-artifacts/production-chain-500-nms07-interp2-20260714-141758/input-500.mp4` | `01d8c150fd6e16d95f9bf6de04df8224f43607b069da18cc8e4ed6e41906599f` | 1280x720, 25 fps, 500 frames |
| held-out B | `basketball-sam/input_video/cba_test1.mov` | `61f09f8b205dd24accf3c7d4c07634099483235c1cc9fc4b36b7acad493cb6d1` | 1280x720, about 25.02 fps, 957 container / 913 decoded frames |
| held-out C | `basketball-sam/input_video/testing.mp4` | `4a9a287b5b5e99c0d94a52b25a647f4e59b35f4acd18fe1beed5aad968e0f06e` | 848x478, 50 fps, 698 frames |

Visual inspection confirms three different games/domains: the historical 500
artifact is a CBA broadcast, `cba_test1.mov` is a different CBA matchup, and
`testing.mp4` is a FIBA Syria/Jordan broadcast.

The current `cba_test3.mp4` has SHA-256
`820e4935c77a8031f4bc4e2ea5c2efefe843d0a634cc73234c14f75b0fd90671`,
1280x720, about 24.98 fps and 2,298 container / 2,133 decoded frames. Its known live shots are 25--488,
905--1410 and 1608--2101. The historical 500 artifact has matching-looking
shot boundaries but decoded frame signatures checked at frames 0 and 499 did
not match the current `cba_test3.mp4`. It must therefore remain an independent
canonical encoding until provenance is proven.

## Reusable 500-frame artifacts

The historical pipeline directory contains:

- 7,074 frozen detection rows, SHA-256
  `ea4ec3afb4ddc7a830c19986930024d542e600a4125a2167728f7cb561b710e3`;
- one 464-frame live shot at frames 25--488, player mean 10.58;
- 4,337 OccluBoost tracklet rows;
- 4,328 smoothed/interpolated rows across 33 IDs and 464 unique live frames;
- before/after candidate overlays, court/team experiments and execution logs;
- provenance `source_local_commit=6f7fc9c+working-tree-nms-merge-interpolation`.

These assets may be reused only when the input and every dependency checksum
matches the R9 manifest. The provenance names a dirty historical worktree, so
R9 must bind actual files rather than relying on the commit string alone.

## Existing GT and review coverage

The CBA3 identity benchmark v2 is bound to the current `cba_test3.mp4` SHA-256
and contains a 220-pair candidate pool. The latest corrected review file has
189 human-reviewed rows, but only 27 `same`, 40 `different` and 2 `uncertain`
labels; 120 reviewed rows are excluded and 31 pool rows remain unreviewed.

Therefore the historical 189-review count does not satisfy R9's requirement
for at least 100 candidate continuations and 100 candidate rejections. It is
regression evidence only. Game B/C need new checksum-bound tracking GT and
blind association-event review.

The existing `runs/cba2_occ_rec2/tracks.jsonl` is tied to
`cba_test1.mov` and provides 913 processed frames/12,223 rows, so it can seed
annotation and comparison. No equivalent persistent detection/tracking output
was found for the full `testing.mp4`; it must be generated after planning
approval.

## Resource and safety conclusion

No compute-heavy job was required for this inventory. R9 execution must keep
GPU jobs sequential, pin CPU work to cores 0--3 at nice 10 with one numerical
thread, use durable artifact paths, and leave EasyTier unchanged.
