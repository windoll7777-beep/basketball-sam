# v46 court advisory → identity readiness（2026-08-11）

## 接入

- 不改 Gold 本体；在 `automatic_identity_purity_benchmark_config.json` 另绑五场
  checksum-bound court advisory package。
- readiness 按 `(shot_id, tracklet_id, frame_idx)` 精确连接 Gold observation。
- 缺 key、重复 key、unsafe manifest、checksum 漂移均失败关闭。
- v46 `anchored|flowed|interpolated|held` 纳入 provenance；`unavailable` 或
  `outside` 没有有限坐标，不计 usable court evidence。

## 实测

| game | Gold matched | usable inside | source 摘要 |
|---|---:|---:|---|
| test5 | 983 | 782 | anchored 14 / flowed 969 |
| test6 | 757 | 707 | anchored 96 / flowed 661 |
| test7 | 874 | 788 | anchored 65 / flowed 809 |
| test8 | 1177 | 865 | anchored 71 / flowed 1098 / held 8 |
| test9 | 913 | 690 | anchored 55 / flowed 858 |

合计 4704 个 Gold observation 精确匹配，3832 个有可用 inside court 坐标；
`court_evidence_ready=true`（5 场）。这只表示 court 消融已有足够的
game-disjoint advisory 输入，不表示坐标准确率、identity 准确率或 production promotion。

## 当前剩余 Gate

- `purity_ready=true`
- `court_evidence_ready=true`
- `real_cross_track_connector_ready=true`：readiness 已绑定 owner-single-review
  cross-track Gold（26 same / 100 different / 12 excluded）。
- `named_identity_ready=false`
- `team_evidence_ready=false`
- 因此 `production_promotion_ready=false`，符合 fail-closed 预期。

## Connector Gold 补绑定

随后将
`outputs/cross-track-identity-owner-single-review-gold-v1/manifest.json`
及其 `reviewed_relations.jsonl` 纳入同一 readiness：

- manifest SHA256：
  `794c511694d71ab5ef1efd95283b9f3481c54643f5eb8e124aeb6666793e9217`
- reviewed ledger SHA256：
  `58e65136d141e6218f6d4f8b73a63b20215b1b96eb5f2b7c61daa113c24059b3`
- eligible：26 same / 100 different；excluded 12。
- review tier 如实为 `owner_single_review`，不是 independent dual review。
- `global_candidate_universe_complete=false` 保持不变；ready 只表示已经能在冻结
  feature-evidenced cross-raw scope 上评估 connector，不授权 production promotion。
