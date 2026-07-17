# Design

## Inputs and Provenance

- Identity labels: `tracklet_links_gt.labels.corrected-v2.jsonl` plus the curated
  identity-clustering labels. Only `Same` edges and within-tracklet samples form
  positives; `Different` edges and same-frame players form negatives.
- Clean samples: `/home/d0ng/basketball-artifacts/sam-reid-full-3shots-v1-quality/`.
- Baseline features: generic OSNet, sports OSNet (evaluation-only until its
  license is cleared), and KPR prototypes under
  `/home/d0ng/basketball-artifacts/reid-kpr-full-clean-v1/`.
- Evaluation benchmark: `reid-identity-benchmark-v2`, currently 220 pairs. Its
  existing pair-index split must not be used for training because the same
  tracklet or identity can leak across splits.

Every generated manifest records the source paths, SHA-256 checksums, Git
commit, random seed, split version, model/weight identifier, and license status.

## Split Contract

1. Build connected identity components from curated `Same` edges.
2. Reject a component if it contains a `Different` edge, a same-frame overlap,
   or a team conflict.
3. Assign whole identity components to train/validation/test. Never split one
   identity or tracklet across partitions. Deterministically stratify a minimal
   disjoint pair of `Same`/`Different` evaluation anchors into validation and
   test before sample-count balancing, then prefer graph-adjacent identities
   while filling without avoidable ratio overflow. This keeps both held-out
   partitions evaluable without turning evaluation edges into training
   identities.
4. Where only one game is available, keep whole shots grouped and report that
   cross-game generalization remains unmeasured. R9 owns the cross-game gate.
5. Generate train hard negatives only from train identities. Evaluation labels
   may determine held-out stratification only; they never create training
   identities or mining examples. Threshold selection uses validation only.

## Training Strategy

- Start from pretrained weights; never train a backbone from scratch.
- Baseline is frozen pretrained feature extraction with the existing evaluator.
- Primary fine-tune loss is batch-hard triplet over clean crops. Optional ID
  classification is enabled only for conflict-free curated identity components.
- Part visibility and temporal consistency are separate ablations, not bundled
  into the first result.
- Samples marked `heavy_occlusion`, `multi_person`, `bad_bbox`, or `non_player`
  are excluded. Partial visibility may be used only with an explicit visibility
  mask.
- Same-team, same-frame players are prioritized as hard negatives; uncertain
  pairs never become positives or negatives.

## Evaluation and Promotion

Thresholds are selected on validation only and then frozen for test. Report pair
precision/recall/F1, false merges, missed merges, same-team hard-negative
precision, runtime, and peak GPU memory. A candidate is promoted only if pair
precision does not regress and it satisfies the parent task gate: at least +3
points pair F1/IDF1 or at least 20% fewer ID switches. Otherwise retain the
pretrained baseline and record a no-go result.

## Resource and Recovery Boundaries

- Target worker: `bb198`, NVIDIA RTX 3060 Ti 8GB.
- `bb198` CPU must not be left unbounded. Lightweight manifest jobs use one
  core and `nice -n 19`. Training/preprocessing starts with two CPU cores and
  may use three or four after observing stable load and memory. BLAS/OpenMP
  thread counts stay explicit so libraries cannot multiply worker threads.
- PyTorch DataLoader starts with `num_workers=2`; it may increase to at most 4
  after load/memory observation. The GPU may run at full utilization, but never
  run ablations concurrently on this worker.
- Use deterministic seeds, mixed precision, small PK batches, periodic
  checkpoints, and resumable logs under
  `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/`.
- Remote crops, embeddings, and weights stay out of Git. Git contains only code,
  manifests without bulky arrays, configs, metrics, and task documentation.
- If the worker disconnects, resume from the last checkpoint; do not restart or
  overwrite a completed run directory.
- Run A0 in an isolated, lockfile-backed `uv` project with a driver-compatible
  PyTorch build. Do not mutate `bb_venv` or update the host NVIDIA driver for
  this experiment. The trainer refuses CUDA fallback and refuses to start below
  the configured free-memory gate.
