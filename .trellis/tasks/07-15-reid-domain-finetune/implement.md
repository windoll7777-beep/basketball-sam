# Implementation Plan

1. Freeze inputs.
   - Record checksums for labels, clean sample manifest, baseline weights, and
     `reid-identity-benchmark-v2`.
   - Audit weight and dataset licenses; mark sports OSNet evaluation-only until
     cleared.
2. Replace the pair-index split with a deterministic identity/tracklet-grouped
   split and add leakage/conflict self-tests. Reserve disjoint validation/test
   Same+Different anchor pairs before balancing remaining identities, and audit
   the selected anchor pair IDs so a sparse benchmark cannot silently produce
   an empty threshold-selection split. Prefer the smallest valid anchors and
   graph-adjacent fill so held-out coverage is not limited to the two anchors.
3. Add a training-manifest builder that emits conflict-free identities,
   positives, same-team hard negatives, split membership, and provenance.
4. Reproduce frozen generic OSNet, sports OSNet, and KPR baselines on the new
   split before training.
5. Implement a resumable pretrained-backbone trainer for the 8GB worker.
   - Use one CPU core for lightweight manifests. Start training with two CPU
     cores and `num_workers=2`; raise to at most four only after the worker
     remains stable. Keep BLAS/OpenMP thread counts explicit.
   - Run only one training or evaluation process at a time on `bb198`.
   - Run A0: batch-hard triplet.
   - Run A1: A0 plus ID classification on curated components.
   - Run A2: best prior run plus part visibility.
   - Run A3: best prior run plus temporal consistency.
   - Before A0, pass a two-batch CUDA smoke run in the isolated `uv` runtime;
     require at least 3,500 MiB free GPU memory and record peak allocation.
6. Select thresholds on validation only; run the held-out test once per frozen
   candidate with `eval_reid_osnet_checkpoint.py` and write a common-format
   ablation table. The trainer itself must not emit test metrics.
7. Inspect every test false merge and the highest-scoring same-team hard
   negatives. Record `Go`, `Conditional Go`, or `No-Go` with the unique main
   remaining cause.
8. Integrate only a promoted checkpoint into R8 conservative fusion; otherwise
   keep the current KPR/attribute baseline.

## Validation Commands

- Training-manifest schema, checksum, split leakage, team conflict, and
  same-frame conflict tests.
- Deterministic rerun check with the same seed.
- Baseline and ablation evaluation through the same pair evaluator and fixed
  candidate list.
- `git diff --check` and the existing association test suite before commit.

## Review Gates

- Review the grouped split and license audit before starting GPU training.
- Review validation metrics before opening the held-out test results.
- Review false merges before any R8 integration.
