# R9 blind-review GT (CBA) and Game B pair metrics

Date: 2026-07-20

Status: association-event human GT frozen for Game B (cba-test1); Game C
(testing-fiba) excluded per reviewer scope decision. First held-out pair
metrics computed against frozen GT.

## Scope decision

Reviewer restricted the association-event review to CBA footage only
(`cba-test1`, 110 of the 200 selected items). The 90 `testing-fiba` items
were not reviewed this round; cross-game identity evidence for Game C is
therefore **not covered** and R9 conclusions this round are CBA-only. The
filtered reviewer package (`blind-review/reviewer-package-cba/`, 110 items,
545 files, per-file SHA verified locally) keeps original `review_id`s.

## Frozen GT

- Labels: `blind-review/review-labels-d0ng-cba-v1.jsonl` (raw export,
  109/110 items, reviewer `d0ng`, total 2,136 s, median 3 s/item).
- Frozen GT: `blind-review/blind-review-gt-cba-v1.jsonl`, SHA-256
  `b3d79c983707337b8da2f87c7d05d9674f11a83b6f4d2626d5d6c942f1f37672`.
- GT counts: 21 same / 69 different / 19 uncertain. Reviewer distinguished
  individual referees (different referees = different).
- Summary: `blind-review-gt-cba-v1-summary.json`.

## Game B pair metrics vs frozen GT

Computed on the 87 items with a decisive human label and a non-abstain
pipeline decision (19 human-uncertain + 3 pipeline-uncertain excluded):

| variant | TP | FP | FN | TN | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (motion-only) | 4 | 0 | 15 | 68 | 1.000 | 0.211 | 0.348 |
| B (A3 appearance) | identical to A in this sample | | | | | | |

- Zero false merges for both variants (precision 1.0) — the conservative
  association's hard-gate claim holds on CBA held-out review.
- Recall 0.211: only 4 of 19 human-confirmed true continuations are
  accepted; 15 are missed merges. Fragmentation cost is high.
- A and B made identical decisions on all 109 reviewed items: the A3
  appearance path produced **no measurable pair-level change** on CBA
  held-out data, consistent with the online ablation no-go and with the
  jump-event GT v2 finding (93% of jump events carry no identity pair).

## Reviewer observations (feeds §5)

Reviewer noted boxes frequently include bystanders' feet/edge pixels and
mixed-person content, and proposed fine person-level cropping/segmentation
before identity judgment or feature extraction. This matches the documented
prototype-contamination failure mode and the §5 category-sensitive feature
direction (SAM/pose-guided clean regions, part visibility, jersey region,
trajectory continuity) — to be evaluated against the now-frozen GT harness
rather than adopted by intuition.

## Next

1. Tracking GT correction (box-level GT) remains the only unopened GT layer;
   per-game HOTA/AssA/IDF1/IDsw stay frozen until it is done.
2. Pair-level gate readout (CBA scope): precision holds, recall low, B shows
   no gain over A → appearance promotion remains unsupported; production
   stays motion-only A. License gate also still unresolved.
3. §5 experiment candidates ranked by cost: SAM-masked crops → pose-guided
   jersey-region crops → KPR part-visibility features; each measured
   against the frozen pair GT and jump-event GT before any adoption.
