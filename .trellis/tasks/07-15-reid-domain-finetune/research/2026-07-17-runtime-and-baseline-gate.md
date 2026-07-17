# Runtime and Frozen Baseline Gate — 2026-07-17

## Accepted manifest

- Builder commit: `41b1c92`.
- Remote artifact:
  `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/training-manifest-41b1c92`.
- 5,791 accepted samples, 65 identities, zero rejected identities.
- Identity-disjoint splits: train 4,055 samples / 30 identities; validation
  868 / 19; test 868 / 16.
- Full validator checked every image path. Evaluation-only coverage is 11
  validation pairs (6 Same / 5 Different) and 7 test pairs (4 Same / 3
  Different).

## Frozen baselines

Thresholds were selected on validation only and frozen for test.

| Model | Validation F1 | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| generic OSNet pair scores | 0.857 | 0.750 | 0.750 | 0.750 |
| KPR medoid | 0.857 | 0.667 | 1.000 | 0.800 |

Metrics artifact:
`/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/frozen-baselines-41b1c92`.

## Weight and license gate

- Sports OSNet exists at
  `/home/d0ng/gta/gta-link/reid_checkpoints/sports_model.pth.tar-60`, size
  30,393,613 bytes, SHA-256
  `8d5b2fd8763db34c2aad69810466adf413f0426d9f8119d322227e0e639c5fbd`.
  Its license remains unclear, so it is evaluation-only and cannot be promoted.
- KPR exists at `/home/d0ng/kpr/pretrained_models/kpr.pth.tar`, size
  403,457,219 bytes, SHA-256
  `9bea1e6dd887fb7af8c2f154912cce846c8c809c4c2357df4b89282889b31a20`.
- OSNet x1.0 ImageNet initialization exists at
  `/home/d0ng/.cache/torch/checkpoints/osnet_x1_0_imagenet.pth`, size
  10,910,553 bytes, SHA-256
  `fe2d63f9157c28a4a8d8ca29bec12d5b2988ac0346d712025789ea9174968e79`.
  A0 remains internal-evaluation-only until the pretrained data/weight license
  is explicitly cleared.
- The MSMT17 weight used to produce the generic frozen pair scores was not
  found locally. The frozen score file remains usable as a checksum-pinned
  baseline, but it is not a valid fine-tuning initialization.

## CUDA runtime gate

- Worker: RTX 3060 Ti 8 GB; driver `535.309.01`.
- Existing `bb_venv`: PyTorch `2.12.1+cu130`; system Python sees
  `2.11.0+cu130`. Both reject driver 535 and report CUDA unavailable.
- `uv 0.11.28` was installed without changing shell profiles.
- Isolated project: `/home/d0ng/reid-r7-runtime`.
- Requested runtime: PyTorch `2.5.1`, torchvision `0.20.1`, official CUDA 12.1
  wheels. Installation completed successfully and is limited to CPU 0-3 with
  two concurrent downloads and two concurrent installs.
- CUDA validation passed: the isolated runtime reports `2.5.1+cu121`, CUDA
  12.1, and the RTX 3060 Ti. OSNet x1.0 builds with a 512-dimensional feature
  head. Existing non-Torch dependencies are appended from `bb_venv` only after
  the isolated runtime has imported its driver-compatible Torch build.

## A0 launch gate

The trainer must pass all of the following before a full run:

1. `torch.cuda.is_available()` is true in the isolated runtime.
2. At least 3,500 MiB GPU memory is free.
3. A one-epoch/two-batch smoke run completes with AMP and two DataLoader workers.
4. Validation covers all 11 pairs; test pairs are not evaluated during training.
5. The full run is the only training/evaluation process launched on this GPU.

## A0 result

- Artifact: `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/a0-triplet-c9ecd3b`.
- Best checkpoint: epoch 2, SHA-256
  `eb0170abc4b0faf1ba8015523ba6e1b392452a22f10e700133339c0b935e9a19`.
- Validation: 11/11 pairs covered, precision/recall/F1 = 1.0/1.0/1.0.
- Frozen test: 7/7 pairs covered, precision 1.0, recall 0.75, F1 0.857.
  There were zero false merges and one missed merge (`5:16__5:19`).
- The +5.7 point test F1 gain over frozen KPR (0.800) clears the +3 point
  experimental promotion gate, but the result remains conditional because the
  test set has only seven pairs and the ImageNet initialization license has not
  been cleared for promotion.

## A1 result and decision

- Variant: A0 batch-hard triplet plus identity cross-entropy at weight 1.0.
- Artifact: `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/a1-id-triplet-7cf6c92`.
- Best checkpoint: epoch 3, SHA-256
  `ed5512f6514c1e9bb369a29ea324c429699b109d5fd58164986c6bd77cee0744`.
- Validation: 11/11 pairs covered, precision/recall/F1 = 1.0/1.0/1.0.
- Frozen test: 7/7 pairs covered, precision 0.667, recall 1.0, F1 0.800.
  There were two false merges (`3:15__3:20` and `5:19__5:21`) and no missed
  merges.
- A1 is not promoted: it regresses A0 test F1 by 5.7 points and introduces two
  false merges. A0 remains the current best experiment because it has higher
  F1 and zero false merges.

## A2 part-visibility result and decision

- A direct OSNet part-visibility loss was rejected because the accepted
  training manifest has no explicit human-part visibility mask. Its SAM mask is
  a foreground mask and cannot be treated as a part-occlusion label.
- The bounded A2 input-branch ablation fused frozen A0 cosine scores with the
  existing KPR medoid score, whose part cosines are weighted by paired KPR
  visibility products. Both the fusion weight and threshold were selected on
  validation only.
- Artifact:
  `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/a2-part-fusion-9659716`.
- Full held-out coverage passed: validation 11/11 and test 7/7. The validation
  selector chose primary A0 weight 1.0 and KPR part-visibility weight 0.0.
- Frozen test therefore matched A0 exactly: precision 1.0, recall 0.75, F1
  0.857, zero false merges, and one missed merge (`5:16__5:19`).
- A2 is No-Go: the visibility branch contributes no validation-selected weight
  and produces no improvement over A0.
- This artifact is also explicitly non-promotable because the historical KPR
  prototype lacks frozen upstream pose and generation checksums. The evaluator
  checksum-binds the manifest, A0 checkpoint and scores, frozen KPR prototype
  and scores, current KPR weight reference, and config reference without
  claiming the missing historical provenance.

## A3 temporal-consistency result and decision

- A3 keeps the A0 triplet objective and adds temporal cosine consistency at
  weight 0.1. The sampler injects real same-tracklet adjacent-frame pairs with
  `0 < frame gap <= 30`; it does not use augmentation consistency as a temporal
  proxy.
- Temporal input coverage: 26/30 train identities (86.7%), above the frozen
  80% launch gate. The completed 20-epoch run consumed 63,181 eligible temporal
  pairs and peaked at 737.5 MiB allocated GPU memory.
- Artifact:
  `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/a3-temporal-w01-07c1e6f`.
- Best checkpoint: epoch 1, SHA-256
  `59a05f4351f9b6ef7616914a0f7aa470949f449b800920b88c6401352731c95e`.
- Validation: 11/11 pairs covered, precision/recall/F1 = 1.0/1.0/1.0.
- Frozen test: 7/7 pairs covered, precision/recall/F1 = 1.0/1.0/1.0,
  with zero false merges and zero missed merges.
- A3 is Conditional Go: it improves A0 test F1 by 14.3 points without a
  precision regression and clears the +3 point promotion gate. Integration is
  still blocked by the seven-pair test size and unresolved ImageNet
  initialization license.

## Common ablation table

All thresholds and A2 fusion weights were selected on validation only. Test was
opened once for each frozen candidate.

| Candidate | Added branch/loss | Test precision | Test recall | Test F1 | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| generic OSNet | frozen baseline | 0.750 | 0.750 | 0.750 | baseline |
| KPR medoid | frozen part visibility | 0.667 | 1.000 | 0.800 | baseline |
| A0 | batch-hard triplet | 1.000 | 0.750 | 0.857 | prior best |
| A1 | A0 + ID classification | 0.667 | 1.000 | 0.800 | No-Go |
| A2 | A0 + KPR visibility input | 1.000 | 0.750 | 0.857 | No-Go (weight 0) |
| A3 | A0 + temporal consistency | 1.000 | 1.000 | 1.000 | Conditional Go |
