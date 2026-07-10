# 阶段 D：离线全局关联与人工质检闭环

## Goal

在 per-shot tracklets 之上，用可解释的离线全局优化减少遮挡/短暂消失导致的碎片与 ID switch；对证据不足的候选输出 `uncertain` 并进入人工 QA，而不是强制生成错误身份。

## Requirements

- V1 不新增深度模型；先使用已有球队、Kali 球场坐标、速度和可选 sports ReID embedding。
- hard constraints：同帧互斥、可靠跨队禁止、速度上限、时间顺序、shot 边界规则。
- soft score 必须可解释并写入每条关联的 reasons/components。
- 输出 `tracks_global.jsonl` 和 `qa_queue.jsonl`。
- QA 至少支持：回看片段、合并 tracklets、拆分 global ID、拒绝候选、记录操作者和时间。
- 所有人工修改以 patch/event log 保存，不直接覆盖原始 tracklets。
- 做 feature ablation：motion only、+team、+court、+appearance。

## Promotion Gate

在 held-out 片段上满足任一：

- IDsw 相对 per-shot baseline 降低至少 30%；或
- IDF1/AssA 提升至少 3 个百分点；

同时：recall 下降不超过 2 个百分点、零跨队硬冲突、强制错误合并不增加。

## Acceptance Criteria

- [ ] synthetic tests 覆盖同帧互斥、跨队禁止、速度越界、遮挡后恢复和 ambiguous case。
- [ ] 输出 accepted/rejected/uncertain/manual 状态及原因。
- [ ] QA patch 可以重放，重复执行得到相同 corrected tracks。
- [ ] 完成 ablation 与 held-out 指标。
- [ ] 统计 uncertain 比例和每分钟人工操作次数。
- [ ] 未过 gate 时明确回退到 per-shot IDs + QA，不继续堆特征。

## Non-Goals

- 不承诺自动识别姓名或球衣号码。
- 不把 pose 角度作为身份特征。
- 不训练端到端 transformer tracker。
- 不实现实时全局关联。

