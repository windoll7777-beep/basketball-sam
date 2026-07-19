# R9 jump-event identity GT v2

Date: 2026-07-19

Status: event-level human identity GT frozen (v2). Identity accuracy metrics
for held-out games remain unopened; this GT covers only the 73 historical-500
`normalized_jump` events from the online ReID B variant.

## Review process and integrity

- Round 1 (blind, reviewer `d0ng`): 73 items via the anonymous reviewer
  package (binding SHA `276402e3eca94433e0f6f7d37a23020ce01dca838623c8cf3082c38dd04c3f93`).
  Result: 4 different, 1 same, 68 uncertain; raw export preserved at
  `jump-review/review-labels-d0ng-v1.jsonl`. The high uncertain rate was
  itself evidence: most events presented no decidable identity pair (empty or
  object boxes).
- Round 2 (AI-assisted re-triage, same reviewer confirming): every case
  re-examined at full resolution with reviewer-sighted corrections. A YOLOv8n
  person-presence pre-screen was evaluated and **rejected** (false negatives
  on tight crops, e.g. a clear person missed in `ev-5f4287cd7782bcb7`).
- Reviewer rulings during round 2:
  - New taxonomy: `same` / `different` / `lost` (one side person, other side
    empty/object — determined failure, target lost) / `ghost` (no complete
    person on either side — vacuous) / `uncertain`.
  - `#8` same→lost (referee, then ad board), `#14` different→lost (left side
    banner/referee mix, right side player), `#46` different→lost (orange
    player, then sideline person, then empty).
- GT v2 file: `jump-review/event-identity-gt-v2.jsonl`, SHA-256
  `0d8593f740cd71e5374ab9c0b860d557f32224ed19787e79f90ead6f1f9928d0`,
  with per-item `gt_source` (`user-v1-confirmed` / `user-v2-ruling` /
  `ai-v2-user-rule` / `ai-v2`). Summary:
  `event-identity-gt-v2-summary.json`.

## Frozen outcome (73 jump events, online ReID B, historical 500)

| label | count | share |
|---|---:|---:|
| same (identity preserved) | 3 | 4% |
| different (confirmed ID switch) | 2 | 3% |
| lost (person → empty/object) | 27 | 37% |
| ghost (no person either side) | 41 | 56% |
| uncertain | 0 | 0% |

Confirmed identity pairs (usable for category-sensitive feature work in §5):

- same: `#3` (referee), `#4` (referee), `#54` (orange player, user-confirmed)
- different: `#1` (white→orange, user-confirmed), `#44` (orange foreign
  player→orange domestic player, user-confirmed)

## Findings

- 68/73 (93%) of jump events present no identity pair at all: the aggressive
  online ReID configuration mostly produces coasting boxes that drift across
  empty court, floor logos, ad boards and the stanchion. This is a harsher
  failure mode than ID switches and independently confirms the recorded
  no-go for the generic online ReID route.
- All three preserved identities are visually distinctive targets (two
  referees in black, one distinctive player); generic appearance only works
  when the target cannot be confused with teammates — direct motivation for
  basketball-specific, category-sensitive features.
- Confirmed same-team switch `#44` shows the core hard case survives even
  where boxes are clean.

## Next

1. With the offline blind review (100+100) still outstanding, held-out
   identity metrics stay frozen; production remains motion-only A.
2. §5 category-sensitive feature experiment now has 5 clean event pairs plus
   27 lost / 41 ghost failure examples as negative evidence.
3. Any label errata goes in as versioned v3; v2 files are immutable.
