# R9 input freeze — 2026-07-18

## Result

**Stage 1 passed.** Commit `61f72e3` freezes three distinct games with 1,993
selected live frames. The longest continuous live shot is 913 frames, and two
games are reserved as the R9 parameter-frozen promotion set.

The authoritative manifest is on bb198:

`/home/d0ng/basketball-artifacts/reid-production-r9/61f72e3/manifest/dataset-manifest.json`

SHA-256:
`f2010f874487339186f46075ba2784cccdd7386ddca0ad263b4587b08d9c7a96`.

An independent rerun produced a byte-identical manifest with the same hash.
The frozen spec SHA-256 is
`c18638800f8245c9c0e9e1419059406e319ef2279809357e0a9590857c413030`.

## Selected games

| Game | Role | Reviewed live shots | Live frames | FPS |
|---|---|---|---:|---:|
| historical-500 | regression | 25--488 | 464 | 25 |
| cba-test1 | promotion | 0--912 | 913 | 1276/51 |
| testing-fiba | promotion | 0--465, 548--697 | 616 | 50 |

Total selected live frames: **1,993**. Longest continuous live shot:
**913 frames**.

## Container versus decoded frames

The freeze tool uses `ffprobe -count_frames` and prioritises
`nb_read_frames`. `cba_test1.mov` declares 957 frames in the container but only
913 decode successfully. The same issue exists in the current local CBA3 file:
2,298 container frames versus 2,133 decoded frames. R9 therefore binds decoded
frame counts and boundary RGB24 hashes rather than trusting container headers.

## Cut review

- `cba_test1` raw SceneDetect output had a boundary at 537. Frames 535--538
  show one continuous broadcast view, so the boundary is explicitly recorded
  as `merge_false_positive`. The reviewed result is one live shot, 0--912.
- `testing` boundaries 466 and 548 are true cuts: court to player close-up and
  close-up back to court. They remain live/nonlive/live boundaries.
- Every raw boundary requires an explicit `keep_cut` or
  `merge_false_positive` decision in the Git-tracked spec. Silent shot-file
  editing is rejected by the manifest tool.

The audit contact sheets are checksum-bound in the manifest. No identity GT or
A/B association metric was read during clip selection.

## Detector environment incident

The first `testing.mp4` detection launch failed before processing a frame:
`bb_venv` now contains PyTorch `2.12.1+cu130`, while the host driver reports
CUDA 12.2. The failure log is retained under the R9 artifact root. No driver or
environment was modified. The existing `sam3_venv` has PyTorch `2.5.1+cu121`,
successfully initialised the same GPU and produced all 698 frames sequentially.

The frozen testing detection cache has 8,956 rows and SHA-256
`60e89d26313b9f7091c83db8b80e9c5af773f0460252dc5564813b245ec48245`.
GPU returned to idle at 44 C. CPU execution stayed pinned to cores 0--3 at
nice 10, and EasyTier was not changed.
