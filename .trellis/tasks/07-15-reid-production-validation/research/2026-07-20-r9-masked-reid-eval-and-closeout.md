# R9 masked-crop ReID evaluation and task closeout

Date: 2026-07-20

Status: final appearance-improvement experiment executed; R9 closed with
motion-only production and documented no-go for generic appearance.

## Masked-crop experiment (reviewer-proposed, agent-built)

Motivation: reviewer observed that boxes include bystander limbs/background
and proposed fine person segmentation before feature extraction. Protocol:
for the 110 frozen Game B GT pairs (90 decisive: 21 same / 69 different),
compute OSNet (msmt17) prototype cosine similarity twice — raw box crops
(production path, boxmot `get_features`) vs SAM2-masked frames
(`sam2_hiera_base_plus`, background zeroed, center-of-box mask-validity
check; 38/660 rows fell back to raw). Same sampled frames for both arms.

Script: `reid-production-r9/e4faaf7/scripts/eval_masked_reid_pairs.py`
(repo: `courtstate/experiments/hota_eval/eval_masked_reid_pairs.py`).
Outputs: `reid-production-r9/e4faaf7/overlap-events/masked-reid-eval/`
(`pair-cosines.jsonl`, `pair-cosines-summary.json`).

### Results (90 decisive GT pairs)

| arm | same mean | different mean | AUC | recall @ zero-FP | best F1 |
|---|---:|---:|---:|---:|---:|
| raw crops | 0.8123 | 0.6138 | 0.9469 | 0.048 | 0.8205 |
| SAM2-masked | 0.8505 | 0.7036 | 0.9013 | 0.095 | 0.8085 |

Masking raises same-pair similarity slightly but raises different-pair
similarity more: removing context/uniform pixels makes same-team players
harder to tell apart (AUC −4.6 pp). Continuation-only subset shows the same
direction (AUC 0.9606 → 0.9182).

### Decision

Masked-crop appearance is rejected. This is the **third independent
rejection** of generic-appearance improvement for this pipeline:

1. fixed-input online ablation (GTA/recovery cause jumps; conservative
   settings remove all benefit);
2. jump-event identity GT v2 (93% of online-ReID jump events carry no
   decidable identity pair; ghost/lost dominates);
3. masked-crop feature evaluation (above).

Any future appearance gain must come from basketball-specific training with
properly licensed data, not inference-time tricks. The remaining §5 work
(category-sensitive features, basketball-attribute training) is parked
behind the license gate (A3 training data declared
`internal-evaluation-only`).

## R9 closeout summary

- Production default: **motion-only A** (zero false merges on held-out CBA
  review, precision 1.000; pair recall 0.211 — conservative fragmentation
  accepted over wrong merges).
- Held-out evidence (CBA-only scope per reviewer decision 2026-07-20):
  A and B identical on 109 reviewed pairs; appearance promotion unsupported.
- Game C (testing-fiba) identity evidence: **not covered** this round
  (reviewer scope); cross-game generalization remains an open item.
- Frozen GT assets: blind-review GT v1 (`blind-review-gt-cba-v1.jsonl`,
  SHA `b3d79c983707337b8da2f87c7d05d9674f11a83b6f4d2626d5d6c942f1f37672`),
  jump-event GT v2 (`event-identity-gt-v2.jsonl`, SHA
  `0d8593f740cd71e5374ab9c0b860d557f32224ed19787e79f90ead6f1f9928d0`).
- Not completed (out of this round's scope): tracking-GT box correction →
  HOTA/AssA/IDF1/IDsw; license clearance; Hermes delivery.
- Demo artifact: Game B motion-A overlay
  (`.../cba-test1-reviewed/overlay/a.mp4`, 36.5 s, global IDs + team colors),
  delivered to the operator's local machine.
