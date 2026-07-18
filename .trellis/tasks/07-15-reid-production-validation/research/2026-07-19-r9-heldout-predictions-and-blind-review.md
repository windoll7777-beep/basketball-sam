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
