# R9 smoke validation

Date: 2026-07-18

## Conclusion

The R9 execution-contract smoke passes at frozen Git commit `9dabc3e` without
opening identity GT. The primary 0--99 source-frame run verifies the complete
SAM/quality/A3/association fallback path. A separately recorded, GT-blind
598--697 source-frame probe verifies that a real quality-gated appearance edge
is evaluated. Neither run changes the production default or provides an
accuracy/promotion claim.

Accuracy metrics remain intentionally unopened until human GT is frozen. HOTA,
AssA, IDF1, IDsw, pair F1, false merge and missed merge are therefore recorded
as `not_evaluated_without_frozen_gt`, not zero and not passed.

## Frozen inputs

- Git commit: `9dabc3e`
- Dataset manifest:
  `/home/d0ng/basketball-artifacts/reid-production-r9/61f72e3/manifest/dataset-manifest.json`
- Dataset manifest SHA-256:
  `f2010f874487339186f46075ba2784cccdd7386ddca0ad263b4587b08d9c7a96`
- Game: `testing-fiba`, source video 848x478 at 50 fps
- Detector cache SHA-256:
  `60e89d26313b9f7091c83db8b80e9c5af773f0460252dc5564813b245ec48245`
- A3 checkpoint:
  `/home/d0ng/basketball-artifacts/reid-domain-finetune-v1/a3-temporal-w01-07c1e6f/checkpoint-best.pt`
- A3 checkpoint SHA-256:
  `59a05f4351f9b6ef7616914a0f7aa470949f449b800920b88c6401352731c95e`
- Association A: appearance disabled
- Association B: identical inputs and hard gates, `ASSOC_USE_APP=1`,
  `ASSOC_W_APP=0.6`
- Time contract: source fps 50, gap limit 3 seconds, extrapolation limit 0.5
  seconds, IDs reset at reviewed cut boundaries

Remote artifact root:

`/home/d0ng/basketball-artifacts/reid-production-r9/9dabc3e/`

## Primary 0--99 smoke

The fixed primary smoke generated 816 player rows and 16 tracklets. SAM accepted
783/816 rows; the mask-aware quality gate retained 539 clean samples; A3
extracted 538 embeddings and covered all 10 eligible tracklets.

The five allowed association edges all had at least one short endpoint without
a legal prototype. This is expected conservative behavior:

- B evaluated zero appearance-available edges.
- All missing-appearance edge costs exactly matched A.
- A/B decisions were identical.
- After removing feature payload fields, all 816 associated track rows were
  semantically identical.
- No cross-team hard gate was bypassed.

This run proves exact fallback but does not by itself exercise a legal
appearance edge.

## GT-blind appearance branch probe

To avoid changing the fixed primary smoke after observing its result, candidate
windows were selected using only tracklet length and temporal non-overlap. No
identity GT, A/B decision or accuracy metric was read. The earliest candidate
window, 100--199, retained two structurally eligible edges after court/team
gating, but the shared endpoint `0:7` had no clean quality-gated crop. Its
13/14 prototype coverage was retained as a failed coverage probe; thresholds
were not relaxed.

The precomputed structural scan had the most eligible non-overlapping pairs in
598--697, so that window was used for the final branch exercise. It produced:

- 858 immutable player rows and 24 tracklets.
- 606 SAM-valid samples and 480 clean quality-gated embeddings.
- Prototype coverage 10/11; missing `2:17` remained frozen.
- 276 audited pair records and 35 allowed edges.
- 90 pairs had reliable, different team assignments; all 90 were rejected.
  Seventeen reached the team gate and were explicitly marked `cross_team`; the
  others were already rejected by an earlier hard gate such as time order.
- One allowed edge with appearance available: `2:1 -> 2:21`.
- Appearance cosine `0.7294305300891151`.
- Appearance cost `0.08117084097326548`.
- A total cost `0.10756562907735609`; B total cost
  `0.18873647005062155`.
- A and B both kept the edge `accepted`; there were no decision changes.
- The other 34 allowed edges lacked a legal appearance endpoint and matched A
  exactly.
- Reliable cross-team allowed edges: zero.
- A/B associated track rows were semantically identical after excluding feature
  payload fields.

The deterministic execution-contract report is:

`/home/d0ng/basketball-artifacts/reid-production-r9/9dabc3e/smoke-probe/testing-fiba/598-697/smoke-contract.json`

SHA-256:
`83a2ba99900e530f90e9509ff7476be68408e041a0840d24ef61da1b05b38626`

## Determinism

The complete 598--697 pipeline was rerun from tracker input through B
association. The following key artifacts were byte-identical:

- tracklets:
  `707ccb457c5655048e09bdc3248a6964f2eb9fe217f4ef788559282939ffd7bc`
- team tracks:
  `0ef3399e8f400a7957f3031d7423f6404f14bd2461ee262487652fa64bfe6f15`
- court-projected tracks:
  `21d8f986e7a509a4f38c6faa84d9ec780981b205b67f87757cbb09d9ad77e70e`
- SAM samples:
  `85ae86910d0bfe3a3efed2a1c296e4d5cc90b6ac54f85cc3ebff42cd01a18481`
- quality samples:
  `705caa29c7f312f1ea433f50e5f64972d09629725ee4b05a3a2dd9d0146aef73`
- A3 embeddings:
  `a47d809791c677925d620cb7d2b53a8c625669346137c1e0c4fe63a6290182c4`
- B summary:
  `99e2f33a28ef05b7129f92788e29656d30cd016dfe92118695681d444eb5cbdc`
- B edge evidence:
  `115cb4db51a2b80d00a2b2ac44553c4e196acc78867f97b5081a559eed5a1cd3`
- B associated tracks:
  `5757b7a3aa384ef53a547aee2fd289be9708ba29e3c6ef08bd4a4d3a7d41b18f`

Manifests containing run paths or creation timestamps are not expected to be
byte-identical. Their deterministic data payloads and key JSONL outputs are the
comparison target.

## Overlay

The A and B overlays were rendered independently from their associated-track
outputs, then trimmed by exact source-frame position to 598--697. Both files
decode as 848x478, 50 fps and 100 frames:

- A:
  `/home/d0ng/basketball-artifacts/reid-production-r9/9dabc3e/smoke-probe/testing-fiba/598-697/overlay/a-598-697-v2.mp4`
- B:
  `/home/d0ng/basketball-artifacts/reid-production-r9/9dabc3e/smoke-probe/testing-fiba/598-697/overlay/b-598-697-v2.mp4`
- SHA-256 for both:
  `d6ec9178404777a8cd85b3d04db83972fa6af2abc2a8f212d8dc34074a576efc`

The byte-identical overlays are expected: appearance changed one candidate
cost, but no final identity decision. They prove rendering and source-frame
mapping, not an accuracy improvement.

## Runtime and incidents

- Every remote CPU command used cores 0--3, `nice 10`, and one numerical-library
  thread. GPU work was serialized.
- EasyTier was not restarted or modified.
- `bb_venv` currently reports a CUDA-incompatible Torch build; no package was
  changed. GPU model stages used the already compatible `sam3_venv`.
- Several SSH sessions timed out while the host remained low-load. Completed
  artifacts survived, and the rerun resumed from durable stage outputs.
- The validator is execution-contract only and refuses to turn missing GT into
  fabricated accuracy values.

## Gate status

Smoke execution contract: **Pass**.

Promotion/accuracy gate: **Not evaluated**. R9 must next generate the full
prediction and blind-review materials, freeze human GT, and only then open
per-game metrics. Production remains on A.
