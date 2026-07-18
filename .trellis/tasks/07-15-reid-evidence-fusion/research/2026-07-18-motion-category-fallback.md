# R8 motion/category fallback result (2026-07-18)

## Decision

**No-Go for both candidates.** Keep evaluation switches available, but leave
production and evaluation defaults unchanged.

- Strict per-class OccluBoost helps clip1, regresses clip2, and is neutral on
  clip3. Across the three clips IDF1 decreases and total ID switches increase.
- Court-coordinate Kalman prediction is neutral on clip1/clip3 and slightly
  regresses clip2. It rejects statistical outliers as designed, but does not
  improve fixed-GT identity metrics.
- No parameter was changed after opening the corresponding fixed-GT metrics.

## Frozen inputs and recovery

- Full detection cache SHA-256:
  `6e7473c9f8f5d2f58bddb101f68c750bde9667d546862c018b1570dd27a3bc83`.
- Fixed clip detections:
  - clip1: `e8c351cd0092c6a59c6f5ea0288c8433c081ef27e46689e3986340ac015e8730`
  - clip2: `68bb4765c0791933dd3602366ce698b946c09c5d11c043ac437930d0df164909`
  - clip3: `89926175857dc94b41a1dec89dc4d2477d6773812bfa2c737205a0b8bc482c10`
- The deleted `/tmp` GT was deterministically rebuilt in the persistent run
  root from the checked-in windows, the nine reviewed non-player removals and
  the five reviewed clean identity merges. It reproduced 2,725 raw and 2,639
  cleaned rows.
- Clean GT SHA-256:
  - clip1: `7ae2304fd6e0c18d657e996d6c482952988026969a77ec9b5c2a695ebd7bb233`
  - clip2: `3698456c0534cd6dbf935724a7c597fbddb0a17f4e115cb29b7f9ddb007e5d3b`
  - clip3: `f0578047ebacbe7d48c81add9c1992341d8f81cab88eed56530b03cf2c3286f7`
  - combined: `9c9074d016ceb184128ff14687d4d2eac8ee083857b4e0db1da39161fb30fa35`

Persistent artifact root:
`/home/d0ng/basketball-artifacts/reid-effect-r8/14dd285/` on `bb198`.

## Strict per-class OccluBoost A/B

Only `per_class` changes. Both variants use the same detections, OccluBoost
parameters, 25 fps, five detector classes and ReID disabled. The instantiated
tracker state was checked as `per_class=False/True`, `nr_classes=5`; the
adapter fails closed on unsupported or mismatched state. Output IDs are
explicitly namespaced by `(class, raw tracker id)` before serialization, so a
numeric raw-ID collision across isolated class trackers is not interpreted as
cross-class continuity.

| Clip | Variant | HOTA | AssA | IDF1 | IDsw | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| clip1 | off | 85.98 | 79.67 | 87.05 | 8 | 98.09 | 97.88 |
| clip1 | on | 88.82 | 84.79 | 91.14 | 7 | 98.20 | 98.09 |
| clip2 | off | 75.65 | 68.13 | 77.81 | 10 | 91.13 | 94.79 |
| clip2 | on | 72.43 | 64.02 | 71.25 | 12 | 89.60 | 94.46 |
| clip3 | off | 71.15 | 62.02 | 69.39 | 7 | 87.05 | 97.16 |
| clip3 | on | 71.20 | 62.22 | 69.52 | 8 | 87.12 | 96.90 |

Per-clip macro deltas (on minus off): HOTA -0.11 pp, AssA +0.40 pp,
IDF1 -0.78 pp. IDsw total changes 25 to 27. Combined is diagnostic only and
also regresses (HOTA 50.68 to 49.14, IDF1 42.68 to 39.64, IDsw 25 to 27).

Determinism check: clip1 `per_class=on` reproduced byte-identical tracks,
SHA-256
`c83269e38d15de0bcffdaa1d711e42c6f2a648d764810cbb25fb03fc1fa0c67d`.

## Court-coordinate Kalman A/B

Implementation commit: `d23d92a`. The evaluation-only model uses state
`[x, y, vx, vy]`, 25 fps, 75 cm measurement standard deviation, 600 cm/s
initial velocity standard deviation, 600 cm/s^2 white acceleration standard
deviation and the 2-D 99% chi-square gate 9.21034. The Kalman branch is limited
to the existing 25-frame extrapolation window. Missing state falls back
exactly to the old court endpoint/extrapolation path.

Synthetic validation passed for deterministic filtering, positive
semi-definite covariance, covariance growth, consistent-candidate acceptance,
outlier rejection, and exact missing-state fallback.

| Clip | Variant | HOTA | AssA | IDF1 | IDsw | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| clip1 | old court motion | 99.47 | 100.00 | 99.47 | 0 | 98.95 | 100.00 |
| clip1 | Kalman | 99.47 | 100.00 | 99.47 | 0 | 98.95 | 100.00 |
| clip2 | old court motion | 94.75 | 92.12 | 92.93 | 2 | 97.46 | 100.00 |
| clip2 | Kalman | 94.19 | 91.04 | 92.39 | 2 | 97.46 | 100.00 |
| clip3 | old court motion | 95.30 | 96.92 | 95.01 | 1 | 93.71 | 100.00 |
| clip3 | Kalman | 95.30 | 96.92 | 95.01 | 1 | 93.71 | 100.00 |

The Kalman gate rejects four additional clip2 edges and two additional clip3
edges. Final assigned tracks change only on clip2. Per-clip macro deltas are
HOTA -0.19 pp, AssA -0.36 pp, IDF1 -0.18 pp, with IDsw unchanged at 3.

The Kalman evaluation uses the frozen reviewed OccluBoost window boxes that
also seeded the fixed GT, so its near-perfect detection scores are expected;
this is an identity-association diagnostic, not an end-to-end detector score.

Determinism check: clip2 Kalman tracks and edge evidence were byte-identical
on rerun:

- tracks SHA-256:
  `54f4741e6f00b93dbbdf2192bceea478a20b8f55461498beeae40459d2e00287`
- edge evidence SHA-256:
  `49b9418d844be6145a9206c86e217164af580262f5464db40e16397c0aa48c1f`

## Operational constraints

All `bb198` CPU work was sequential, pinned to cores 0-3 and run at nice 10
with single-threaded numerical-library settings. EasyTier was not changed or
restarted.
