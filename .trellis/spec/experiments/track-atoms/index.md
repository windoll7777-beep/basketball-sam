# Track atoms 实验规范

> 适用范围：`courtstate/experiments/hota_eval/track_atoms/`。本目录只做 raw track
> 内身份污染边界的诊断与排序；在 Gold-0 达到门槛前，不改变生产跟踪默认行为。

## 输出契约

- 输出必须明确标记 `advisory_only=true`；规则或模型只能提出候选，不能自动切轨、
  合并身份或写入 global ID。
- 每个候选必须携带 raw tracklet、边界前后帧、可复算特征、参数和输入 checksum。
- 人工 Gold ledger 存在冻结 artifact 目录，不提交真实比赛逐帧真值到 Git。
- 图片缺失、描述子不可用或证据冲突时必须安全降级；不得用默认身份填补未知值。
- reviewed ledger 重放后的 atom 仍是 `identity-unassigned`：旧 `gid/team` 只能改名保留为
  `source_gid/source_team` provenance，不得作为活动标签或训练资格；
- `different_identity` 和 `uncertain` 都必须断开 atom。连续转移中无法观察归属的保护区
  输出 `track_atom_id=null` / `unknown_transition`，不得分给左右任一 atom；
- 审核网页使用的数值 gid 只是确定性的临时 UI handle，身份名必须显示 `atom ...`，
  不得冒充最终 global ID；人工确认后才能由 correction/replay 建立身份假设。
- 边界双审的默认入口必须是盲审的一题一页，只提供 `same_identity`、
  `different_identity`、`uncertain` 三种结论；改框、属性和整段改身份留在高级工具，
  不得塞回默认复核流程。
- 双审公开包不得暴露 raw track/frame ID、detector/model score、首审标签或备注；公开
  `review_id` 与私有 manifest 一一映射，导出结果通过输入内容 checksum 绑定后再合并。
- 双审导入必须验证题目全集、唯一 `review_id`、顺序、规范标签和内容 binding，并原样
  归档用户提交；一致且非 `uncertain` 的结论才可标记 Gold-eligible。分歧不得由脚本
  猜测胜负，保守 ledger 一律解析为 `uncertain` 并断开，另生成盲审裁决队列。
- 裁决导入必须精确覆盖上一轮全部 disagreement，校验裁决包与上一轮派生产物 checksum，
  并原样归档提交。明确的裁决可成为 final label；裁决仍为 `uncertain` 时继续断开且
  `gold_eligible=false`，不得为了达到一致率门槛强制改成同人或异人。

## 当前证据范围

gap detector 只审计 raw track 的恢复缺口；连续 detector 以边界两侧稳定窗口和遮挡
保护带提出相邻帧 change-point 候选。球衣颜色、观察队伍、脚点运动残差和框尺度变化
都只是证据，不是身份真值。同队同制服交叉、长出画恢复和精确身份归属仍未覆盖。

当前阈值在 window 2 冒烟后冻结。window 3 必须作为留出窗口先运行 detector，再打开
人工标签；禁止看到留出标签后反复调阈值并回报同一窗口成绩。

连续 detector 的 window 2 开发集 smoke 为 1 TP / 7 FP，只能证明稳定窗召回了一个
此前漏掉的连续换人边界，不能晋升或自动切轨。后续特征/阈值变更必须在新窗口冻结后
评估，不得继续用 window 2 报泛化成绩。

## 晋升条件

迁入 `consumers/` 或改变默认 tracking 前至少满足：

1. 在多个冻结窗口上报告边界 recall、precision 和未覆盖事件；
2. 污染边界召回达到任务 Gate，同时轨迹召回下降不超过 2pp；
3. 候选均经过 Gold 审核，且 atom 内身份纯度达到目标；
4. 连续三次输入相同的运行结果字节一致；
5. 明确 unknown/unreviewed 的传播和回滚路径。

## Quality Check

- 最小合成测试覆盖：明显换人、同人缺口、连续无缺口；
- 真实窗口只报告 smoke/held-out 范围内的结论，不外推整场；
- 报告包含输入 checksum、参数、候选数和 appearance unavailable 数；
- 输出可重放且不含时间戳等非确定字段；
- 盲审包相同输入必须字节一致，公开页不得含首审答案或可反推出答案的原始标识；
- 浏览器暂存必须按内容 checksum 隔离，导出使用规范标签且保留 `uncertain`；
- 双审对账必须输出输入/输出 checksum、逐题 provenance 和可重放 disagreement queue；
- atom builder 必须移除活动全局身份、拒绝冲突 ledger，并在相同输入上字节一致；
- 文档显式列出同制服、连续漂移和不可观测性的限制。
