# 篮球时序身份 benchmark seed 与训练 Gate

## 结论

已把 Window 2 与 CBA3 的 checksum-bound 端点/component 审计统一成篮球时序身份
`benchmark_seed`，但现在不能训练。final identity-atom 对账发现，Window 2 有 3 条
raw-track context 跨过已裁决的 different 边界；先排除这 3 条，再执行每侧至少 4 帧的
长度 Gate。最终仍为 19 pairs（17 same、2 different），另有 20 条因上下文不足被排除。

旧报告中的 `boundary-009/010` 低距离来自混合 pool，不是真实 hard-negative 证据。精确
anchor 重算后只有 `boundary-009` 仍满足同场 hard-negative 判据，距离为 0.346569；但它
的右侧 sequence 同时跨 a01/a02，不能训练。适配器没有复制帧、padding、降低门槛或强行
归人。因此当前可用 hard-negative pairs 仍为 0，GPU 训练 Gate 明确不通过。

## Artifact

路径：

```text
crossgame-temporal-identity-benchmark-seed-v1/
  manifest.json
  samples.jsonl
  sequences.jsonl
  private_pairs.jsonl
  private_exclusions.jsonl
```

- games：2，且都只能是 `development_audit`；
- pairs：19；sequences：38；public samples：220；
- labels：17 same + 2 different；
- identity-scope exclusions：Window 2 为 3，CBA3 为 0；
- short exclusions：Window 2 为 12，CBA3 为 8；
- hard-negative candidates before length Gate：1；通过 Gate：0；
- manifest SHA256：
  `7e3815ea0cb75371f57bd0eb75df8c36ae420a60deb267a773f9beb2450be070`；
- samples SHA256：
  `414ee2f05aabc1fbf7d2ef2148c26e0be26876795307a371ec8e886f51df8a77`；
- sequences SHA256：
  `6740a4e970865b0c7dafd14dafb2398de034ec81c13fb83d5214292e3bdd0dab`；
- private pairs SHA256：
  `43a0aa341d70cfc4973308c713e009f3aa0837a8e7fa3e719d9f4b0314d61a3f`；
- private exclusions SHA256：
  `482fb628cfb2e714b9da6892c9ee9ef9dcfe28dd0e3e5ff4465eeaa06907faba`。

独立双构建整目录逐字节一致。公开 samples/sequences 的 label、case、pair、review、
component、hard-negative 与 eligibility 字段泄漏扫描通过。

旧 seed manifest
`fe4fb9667513c25669f5a0828ea86d2b1eb9b0e3fae2637ed8dd29a18109e54d` 已 supersede；旧目录
完整移动到 `/private/tmp/crossgame-temporal-identity-benchmark-seed-v1-pre-anchor-correction`
作可恢复 provenance，没有静默删除。

## 数据合同

- 公开账本只描述 game、frame、bbox、score 与 sequence sample IDs；
- identity label、pair membership 和 hard-negative 只在本机 private ledger；
- boundary-context source 必须附带 checksum-bound final atom report/rows；每侧序列的全部
  observations 必须落在一个 identity atom，否则只进入 private exclusion；
- 当前 seed 每侧 4–8 帧，只用于 V1 数据/benchmark 接口；目标 temporal attention 仍要求
  每侧 8–16 帧，不能把 pair 总帧数冒充单侧序列长度；
- boundary context 不自动升级成 identity-pure training component；
- provisional/single-review 与已用于开发决策的数据不能充当冻结 test；
- `gold_eligible=false`、`training_allowed=false`、`production_change_allowed=false`。

## 下一 Gate

1. 不再对 Window 2 单观察 a01 跨 atom“补帧”；优先建立另一场未看过指标的双审 Gold，
   按 game 固定 split并收集 identity-pure hard negatives；
2. 新数据每侧至少 4 帧，目标仍为 8–16 帧，并覆盖同制服交叉、背面、低清和遮挡恢复；
3. different/hard-negative 数量达到可评规模后，先跑不训练的 quality-pooling baseline；
4. baseline 与数据 Gate 通过后才在 bb198 上训练 V1，仍禁止 CPU fallback；
5. V1 只比较 generic KPR 与篮球 sequence pooling，不能直接跳到大型 attention/SAM。
