# Window 2 最终边界 detector 审计

## 范围

输入为裁决后的 22 项最终 ledger、冻结 gap v1 输出和 continuous v1 smoke 输出。
`uncertain` 继续触发 atom 安全切分，但明确排除在模型 TP/Gold 指标之外。

确定性报告：`atom-safe/disagreement-review-v1/results/owner-adjudication-v1/`
`final-boundary-detector-audit-v1.json`，SHA256
`0d96deecdc808c64ce42f9e390bf1304bfc1fa32c3e17ce4746282db7a5f9a4b`。

## 结果

### Gap v1

- 全窗 raw-track gap：35；已复核：14；
- detector candidates：2，均为 TP；
- 已复核 Gold：5 different、9 same；
- 2 TP / 0 FP / 3 FN / 9 TN；
- candidate precision：100%；
- 已知正例 recall：40%；
- F1：57.14%。

Precision 覆盖本窗全部两个 detector candidate；recall 只覆盖已复核的 5 个已知正例。
剩余 21 个 non-candidate gap 未全部复核，不能被静默计作 TN，也不能声称 40% 是整窗
完整 recall。

### Continuous v1

- 744 个相邻 split 被扫描，抑制后 8 个 candidate 全部完成裁决；
- 0 confirmed TP / 7 FP / 1 uncertain；
- 可评估 candidate precision 为 0%；
- non-candidate split 未形成完整 Gold，因此 recall 未定义。

早期 `1 TP / 7 FP` 把后来裁决为 `uncertain` 的 `0:24` f226 边界算作 TP，是乐观错误。
该事件在工程上继续切开是正确的，但不能证明 continuous detector 识别出了确定换人。

## 决策

- gap v1 保留作高精度候选器，但 40% 已知正例召回远低于 90% Gate；
- continuous v1 停止扩大当前颜色/observed-team 规则，不晋升、不自动切轨；
- 不在 window 2 继续调阈值；下一轮先对新窗口冻结盲跑，并对这些 FN/FP 做 GPU
  endpoint temporal feature audit，验证身体分区/质量加权特征是否提供新信息。
