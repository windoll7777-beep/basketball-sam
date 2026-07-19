# R9 held-out predictions and blind-review material

Date: 2026-07-19

Status: prediction and review material generated; identity GT and identity
accuracy metrics remain unopened.

## Frozen code and execution contract

- Association and initial blind-review builder commit: `7181512`.
- Cross-shot reset audit fix and final builder commit: `8e6c0d5`.
- Remote scripts: `/home/d0ng/basketball-artifacts/reid-production-r9/8e6c0d5/scripts/`.
- CPU jobs used `AllowedCPUs=0-3`, `Nice=10`, and one numerical thread.
- GPU was idle for association, review material, and overlay rendering.
- Association used `ASSOC_SAME_SHOT=1` and
  `ASSOC_WITHIN_SHOT_ONLY=1`; cross-shot identity is therefore a hard reset.
- A/B used the same frozen boxes, tracklets, team assignments, court coordinates,
  and time-normalized gap limits. Appearance was the only enabled difference.

## Game A: historical 500-frame regression

Root:
`/home/d0ng/basketball-artifacts/reid-production-r9/8e6c0d5/regression/historical-500`

- The frozen source video and detections passed the dataset-manifest contract.
- This regression completed after the first exploratory Game B/C prediction
  pass. The two canonical deterministic reruns then used the declared Game A,
  B, C order; the frozen inputs did not change.
- Replaying the current tracker from those detections produced 4,414 rows,
  SHA-256
  `603909cd3ea44eabd8fec31b6113968be2875df291f4fde8aebc179238be2a4a`.
  The historical tracklet artifact had 4,337 rows and a different checksum, so
  it and every dependent historical team/court/appearance artifact were rejected
  rather than mixed with the current run.
- The replacement chain regenerated 4,414 team rows and 4,414 court rows. Court
  projection marked 2,789 rows inside and 1,625 outside without dropping rows.
- SAM yielded 2,787 valid samples. The quality gate retained 1,810 clean samples
  and froze appearance on 977; embeddings covered 28 of 32 eligible tracklets
  and attached to 1,810 rows.
- The association input contained 45 tracklets in one shot. A produced 90 allowed
  edges, 38 global IDs, 17 accepted tracklets, and 28 uncertain tracklets. B
  produced the same 90 allowed edges, 39 global IDs, 16 accepted tracklets, and
  29 uncertain tracklets. At edge level A had 7 accepted and 3 uncertain
  decisions; B had 6 accepted and 4 uncertain decisions.
- A/B pair sets were byte-equivalent after projection to tracklet keys. Frozen
  invariant drift and hard-rejection bypass were both zero. Appearance was
  available on 27 edge records.
- One decision changed: `1:19 -> 1:30`, accepted to uncertain. Motion/court cost
  stayed `0.196414`; appearance cosine `0.212454` added cost `0.236264`, reducing
  the right margin below threshold. This is a conservative split, not a hard-gate
  bypass.
- A edge evidence SHA-256:
  `0bb270c5c6ee8edc65eba5e90afc8b6c4afdbcc98c49c55575866a92f007f38b`.
- B edge evidence SHA-256:
  `e8ab2cc24a9c3e9620fbab821d61fc36f0daab97c80db5dd872237bfabdd2fd7`.
- The full A/B overlays contain all 500 frames and 4,414 boxes. Their SHA-256
  values are `8f70c7412df23a1013435ef21f738c5ed970ec4067f913712ff4d5177d50c032`
  and `f421f5ffd5b9d376028e034d6bf5d41ff9d96f13bbd095cb4608fdf0e88e0513`.
- A 3.2-second left-A/right-B clip covers the only changed edge:
  `event-1_19-to-1_30-left-a-right-b.mp4`, SHA-256
  `141185c6be89d1a161ad417c13eaccb63d1bad62daab1f6f8f0c57c69f6b7c08`.

## Game B: cba-test1

Root:
`/home/d0ng/basketball-artifacts/reid-production-r9/9dabc3e/heldout/cba-test1-reviewed`

- Source: 913 frames at 25.019607843137255 fps, one reviewed live shot.
- Tracklet rows: 8,459; tracklets: 82.
- A: 289 allowed edges, 75 global IDs, 61 uncertain tracklets.
- B: 289 allowed edges, 74 global IDs, 60 uncertain tracklets.
- Edge records per variant: 3,321.
- A/B pair sets were equal; frozen invariant drift was zero; hard-rejection
  bypass was zero.
- Appearance was available on 69 edge records.
- Five edge decision states changed. Two changes had appearance evidence and a
  changed total cost (`0:18 -> 0:23`, `0:47 -> 0:54`); the other three changed
  through the global reciprocal assignment after the candidate ranking changed.
- A edge evidence SHA-256:
  `1b1b6b8e40aea701f1261bc1415b1daeee6040690d56595a0d3f914b65485c18`.
- B edge evidence SHA-256:
  `8e209d86d3803dd6f9da472dc6209e39a232b8052661b2c239160b1034408488`.

Four left-A/right-B high-risk videos cover all five changes:

- `event-01-0_8-to-0_18.mp4`, 5.915268 s,
  SHA `04beebbcc806835a89f6e1ce03a294172040ad8c0acdcbf0942920f1731173c7`.
- `event-02-0_18-to-0_23.mp4`, 6.674660 s,
  SHA `e2adf9a447a1ee16dbb2e23a953b522020e3cb8a1818e3c8e9557ff2a1796e93`.
- `event-03-0_26-to-0_45.mp4`, 4.276579 s,
  SHA `8872aeb11100babc68c82c91fd7e9d0d7c548bfcda40d0234407c006a4087edc`.
- `event-04-0_47-0_50-to-0_54.mp4`, 5.035971 s,
  SHA `484ffaf5101bd8485589ea5dbf5c7b5e1125e184c58cb01f17080ab26a3aff7d`.

## Game C: testing-fiba

Root:
`/home/d0ng/basketball-artifacts/reid-production-r9/9dabc3e/heldout/testing-fiba-reviewed`

- Source: 698 frames at 50 fps; reviewed live shots are frames 0-465 and
  548-697.
- Tracklet rows: 5,573; tracklets: 88 (`53 + 35` by shot).
- Quality-gated embeddings mapped to 4,226 rows; 1,347 rows used exact
  motion-only fallback.
- A and B each had 437 allowed edges, 74 global IDs, and 40 uncertain
  tracklets.
- Edge records per variant: 3,828. Of these, 1,855 were audited
  `cross_shot_reset` records and were excluded from within-shot review sampling.
- A/B pair sets were equal; decision changes, frozen invariant drift, and
  hard-rejection bypass were all zero.
- Appearance was available on 22 edge records.
- A edge evidence SHA-256:
  `aba27b0b9f2587489ca0d9d5ac535642ecce4234ffcd87869bb3da8ce3ebe282`.
- B edge evidence SHA-256:
  `f09979a929bed797a4c7e1951e91d6ee2499616fd0015cfd8f88b1c91b8bdba3`.
- A and B full overlays each contain all 698 source frames and 5,573 player
  boxes. Both have SHA
  `8758046ab7ca194e53a49251f9aa9f7bd59d4655da5eb062c72baf447dfa7c90`,
  consistent with zero A/B identity changes.

## Blind-review package

Root: `/home/d0ng/basketball-artifacts/reid-production-r9/8e6c0d5/blind-review`

- Binding SHA-256:
  `883379cf029770c5497f57f4c6bc1c505e276ed5d001a3969565bba61651719e`.
- Result manifest SHA-256:
  `8853ca33c88b8787f902fadd39a29a946c6a5b34a42a4a42155cee6bc1a0ebc9`.
- Candidate pool: 5,294 within-shot pairs.
- Selected: 100 continuation + 100 rejection, fixed seed `20260719`.
- Game/FPS distribution: B/25.0196 fps 110, C/50 fps 90.
- Selected coverage: court boundary 98, hard same-team rejection 39,
  long gap 100, short gap 100, multi-person 95, occlusion 128, overlap/time
  order 29. All predeclared minimums passed.
- Evidence crops: 986; shorter tracklets legitimately contribute fewer than
  three endpoint frames.
- Reviewer-only package: 14 MiB, 988 files. It contains only `review.html`,
  `review_items.jsonl`, and anonymous crops. Private candidate and selection
  audit JSONL files remain outside the reviewer package.
- Reviewer package SHA-list SHA-256:
  `dfa1d2b9f84300436ee6b3c3c65463b1071ea8597562b46a04f2c398357a1191`.
- All 988 downloaded reviewer files passed per-file SHA verification locally.

The builder validates video, normalized tracklet, quality, and A/B evidence
checksums; replays normalization from the bound raw input; validates A/B pair
sets, direction, and frozen invariants; verifies cross-shot reset evidence before
excluding it from sampling; and namespaces browser labels by binding SHA.

## Three-run determinism

Two additional association runs were executed serially in Game A, Game B, Game
C order with the same frozen inputs and parameters. For A and B variants of all
three games, `edge_evidence.jsonl`, `tracks_global.jsonl`, `qa_queue.jsonl`, and
`tracks_associated.jsonl` were byte-identical to the first recorded result. The
edge-evidence checksums remained exactly the six values recorded above; no
nondeterministic drift was found.

## License audit

The license gate is not cleared and currently blocks production promotion:

- No top-level `LICENSE`, `COPYING`, or `NOTICE` artifact was found in the
  current repository. Internal ownership may exist, but it is not auditable from
  the frozen repository and therefore needs an explicit owner/license record.
- The A3 run manifest binds training manifest
  `training-manifest-41b1c92` at SHA-256
  `ec5d5050a7675641e2b4b0d40ae4e76e56d98e3ae764897549b09dc6c44eb3e2`.
  That training manifest explicitly declares `data_license` as
  `internal-evaluation-only`, which does not authorize production promotion.
- A3 training imported OSNet from `/home/d0ng/kpr` at Git commit
  `e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa`. That checkout carries
  Hippocratic License 3.0 (license-file SHA-256
  `67bddcd8fa213e00543728ba9aa3e3b23ee96d67cf33f67d05f22339b8e9cb28`),
  whose use and distribution conditions require project-specific legal review.
  The later MIT-licensed inference mirror does not replace the training-code
  provenance.
- The ImageNet initialization is checksum-bound at
  `fe2d63f9157c28a4a8d8ca29bec12d5b2988ac0346d712025789ea9174968e79`
  and maps to the Torchreid OSNet x1.0 download URL, but no weight-specific
  model card or license artifact was found locally.
- The A3 checkpoint itself is bound at
  `59a05f4351f9b6ef7616914a0f7aa470949f449b800920b88c6401352731c95e`
  and has no standalone license record. Its promotability therefore inherits
  the unresolved training-data, training-code, and initialization-weight gates.

This is an engineering license audit, not legal advice. Until the data use is
broadened in writing and code/weight obligations are cleared, appearance stays
evaluation-only and production remains on A.

## Recoveries and non-results

- EasyTier itself remained running, but the OpenWrt peer repeatedly added and
  removed its connection to `192.168.22.1:11010` with `loss_rate=1`. The route
  stayed installed while SSH intermittently failed. No EasyTier restart or
  network-setting change was performed.
- Jobs were launched as transient user systemd services, so successful launches
  survived later VPN loss.
- The first blind-review launch failed before creating output because
  `/usr/bin/python3` had no `cv2`. The retry used the existing
  `/home/d0ng/.venv/bin/python` with OpenCV 4.13.0 and completed normally. No
  package installation was performed.
- No identity labels were read, and no HOTA/AssA/IDF1/ID-switch or pair-accuracy
  result is claimed here. Those remain blocked on the frozen human review/GT.

## Online overlap recovery root-cause audit

The earlier R9 A/B only changed offline tracklet association. It therefore could
not repair an ID that had already switched inside one online tracklet. A separate
execution-contract audit found that `run_tracklets_per_shot.py` documented and
set `TS_REID`, while the tracker loader actually read `TRACK_REID`; the setting
was not propagated. Commit `bcded51` makes the per-shot runner set both the
tracker name and the explicit ReID switch, with a unit test for the environment
contract.

The repaired runner was then replayed on the same historical 500-frame video,
detections, and reviewed shot boundary. The experiment root is
`/home/d0ng/basketball-artifacts/reid-online-occlusion-bcded51/historical-500`.
The motion-only A log records `with_reid=False`; B records `with_reid=True` and
loads the existing generic `osnet_x1_0_msmt17.pt` weights. A reproduced the
authoritative historical tracklet checksum exactly.

The online B result reduced tracklets from 42 to 32, short tracklets under ten
rows from 13 to 5, and increased median tracklet length from 30 to 84.5 rows.
This is genuine fragmentation/coverage evidence, but it is not identity
accuracy. The overlap-churn diagnostic exposed the opposing failure mode:

| diagnostic | motion A | online ReID B |
|---|---:|---:|
| rows | 4,337 | 4,598 |
| crowd-associated starts + ends | 65 | 45 |
| high-overlap duplicate pairs | 23 | 61 |
| normalized same-track box jumps | 0 | 73 |

These measurements are deliberately labeled proxies. True ID switches still
require frozen human identity GT. Their direction nevertheless matches the
reviewed visual symptom: the generic appearance model makes tracks longer while
allowing a surviving ID to jump between same-team players during paint-area
overlap. Fewer output IDs must therefore not be treated as better identity
tracking.

The installed OccluBoost implementation explains a plausible mechanism that is
now being isolated by ablation. With ReID enabled it mixes embedding cost into
primary association, updates the track embedding after every accepted match,
then offers three additional recovery routes: IoU-gated appearance recovery, a
low-confidence second pass, and GTA pure-appearance recovery with no IoU gate.
The current experimental defaults are aggressive (`lambda_emb_multiplier=1.5`,
recovery similarity `0.6` with IoU `0.0`, GTA similarity `0.35` and gap up to 60
frames). Feature updates are confidence-weighted rather than overlap-aware, so a
partially occluded or mixed-person crop can contaminate the prototype and then
drive later reassignment. The next gate is a fixed-input component ablation,
followed by overlap-aware feature freezing only if the component test confirms
that prototype contamination remains.

### Fixed-input component ablation

Commit `e25bc3b` exposed independent GTA and second-pass switches without
changing their defaults. Commits `4a58a01`, `389e966`, and `8471348` added
opt-in overlap prototype freezing and ambiguous-observation deferral. All runs
used the same historical video, detections, shot boundary, generic OSNet
weights, CPU limits and serial GPU execution. Results are diagnostic proxies,
not identity GT:

| variant | enabled appearance path | tracklets | crowd fragmentation | duplicate pairs | jumps |
|---|---|---:|---:|---:|---:|
| C | embeddings loaded; all appearance influence off | 40 | 61 | 22 | 0 |
| D | primary association only | 44 | 69 | 22 | 0 |
| E | recovery only, similarity 0.6 / IoU 0 / age 8 | 34 | 49 | 34 | 33 |
| F | GTA only, similarity 0.35 / gap 60 | 40 | 61 | 50 | 56 |
| G | low-confidence second pass only | 40 | 61 | 22 | 0 |
| H | recovery 0.85 / IoU 0.1 / age 4 | 40 | 61 | 22 | 0 |
| I | recovery 0.75 / IoU 0.1 / age 4 | 40 | 61 | 22 | 0 |
| J | recovery 0.70 / IoU 0.1 / age 4 | 41 | 63 | 26 | 0 |
| K2 | aggressive recovery plus overlap prototype freeze | 51 | 82 | 20 | 9 |
| K3 | conservative recovery plus overlap prototype freeze | 41 | 63 | 23 | 0 |
| L | defer severe-overlap observations | 40 | 60 | 2 | 51 |

GTA is the clearest failure source: it creates most of the observed jump proxy
without reducing crowd fragmentation. Aggressive IoU-free recovery trades
fragmentation for wrong long-distance continuation. Conservative thresholds
and prototype freezing remove the jump proxy only by removing essentially all
recovery benefit. Treating severe overlap as a missing observation drops output
rows from 4,337 to 3,594 and lets the Kalman prediction drift into later jumps.

The fixed-input evidence therefore rejects the current generic online ReID
route. Production remains motion-only, GTA remains unusable for this case, and
the overlap-freeze/defer switches remain experimental and disabled by default.
The next identity experiment must use clean pre/post-occlusion evidence and
event-level human identity GT, then test basketball-specific cues such as team,
jersey region/number and trajectory continuity. More global threshold sweeps
cannot establish precise player tracking.
