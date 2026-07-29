# 篮球时序身份 benchmark seed 与训练 Gate

## 结论

已把 Window 2 与 CBA3 的 checksum-bound 端点/component 审计统一成篮球时序身份
`benchmark_seed`，但现在不能训练。两场 42 条 metric-eligible relation 经每侧至少 4 帧
的长度 Gate 后，只剩 19 pairs（17 same、2 different）；23 条因上下文不足被排除。

最关键的 Window 2 hard different `boundary-009/010` 的 generic KPR distance 分别为
0.134876/0.141956，都落入同场 same 分布，却都只有 3+3 帧。适配器没有复制帧、padding
或降低门槛，而是把它们写进私有补采清单。因此当前可用 hard-negative pairs 为 0，GPU
训练 Gate 明确不通过。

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
- short exclusions：Window 2 为 15，CBA3 为 8；
- hard-negative candidates before length Gate：2；通过 Gate：0；
- manifest SHA256：
  `fe4fb9667513c25669f5a0828ea86d2b1eb9b0e3fae2637ed8dd29a18109e54d`；
- samples SHA256：
  `414ee2f05aabc1fbf7d2ef2148c26e0be26876795307a371ec8e886f51df8a77`；
- sequences SHA256：
  `6740a4e970865b0c7dafd14dafb2398de034ec81c13fb83d5214292e3bdd0dab`；
- private pairs SHA256：
  `cea92fe8328c8a6cb2a50556b48ddf9cd656082b682a1c2e42a830381afe6b55`；
- private exclusions SHA256：
  `2b7aa71ff04d5e378f27654bcb20686c9df64bfa1bad5360e1f7785aa2f45ae2`。

独立双构建整目录逐字节一致。公开 samples/sequences 的 label、case、pair、review、
component、hard-negative 与 eligibility 字段泄漏扫描通过。

## 数据合同

- 公开账本只描述 game、frame、bbox、score 与 sequence sample IDs；
- identity label、pair membership 和 hard-negative 只在本机 private ledger；
- 当前 seed 每侧 4–8 帧，只用于 V1 数据/benchmark 接口；目标 temporal attention 仍要求
  每侧 8–16 帧，不能把 pair 总帧数冒充单侧序列长度；
- boundary context 不自动升级成 identity-pure training component；
- provisional/single-review 与已用于开发决策的数据不能充当冻结 test；
- `gold_eligible=false`、`training_allowed=false`、`production_change_allowed=false`。

## 下一 Gate

1. 只对 `private_exclusions.jsonl` 中两条 hard negative 补足独立、身份纯的左右上下文；
2. 建立另一场未看过指标的双审 Gold test，并按 game 固定 split；
3. different/hard-negative 数量达到可评规模后，先跑不训练的 quality-pooling baseline；
4. baseline 与数据 Gate 通过后才在 bb198 上训练 V1，仍禁止 CPU fallback；
5. V1 只比较 generic KPR 与篮球 sequence pooling，不能直接跳到大型 attention/SAM。
