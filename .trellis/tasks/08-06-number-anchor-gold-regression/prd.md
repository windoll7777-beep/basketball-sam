# 号码锚定 Gold 回归与安全修复

## Goal

把 `number_anchor_pipeline.py` 从“能够跑通的演示管线”修成可由既有 Gold 证据约束的保守身份决策层：自动区宁可低覆盖，也不得把裁判、邻人号码、同时在场的不同球员或 `unknown/held` 合成同一身份；LR 只用于人工队列排序；`test10` 继续封存，作为修复完成后的首次 unseen 验收。

## Background and Confirmed Evidence

- 现有 7 套 `independent_dual_review` Gold：test3/test4/test5/test6/test7/test8/test9，共 137 个身份组件、7896 条观察。组件清单分别位于 `outputs/gold-cba-test*/.../identity_components.json` 与 `component_tracklets.jsonl`。
- 六场跨时段账本 `outputs/feature-fit/temporal-pairs-v1/temporal-pairs-ledger.jsonl` 有 101 对；`held-pairs-v1.json` 留痕剔除 7 对后，干净回归口径为 94 对。Gold/held/unknown 不得被模型分数改写。
- test11 人工确认：
  - `t17` 是裁判，不得成为球员 #21 锚；
  - `t2` 前段主体为红衣 #2，纠缠时读到邻近白衣 #22，整轨锁 #22 错误；
  - `t18` 不是 #22，当前锁错误；
  - `t27` 始终为白衣 #22，可作为可靠锚；
  - 当前 #22 identity 混入多个球员。
- test11 当前输出存在物理违规：`obj_id=22` 在 161/251 帧同时出现多个框，最多 3 框；全部身份共 162/251 帧发生同一 `obj_id` 多位置冲突。
- 新管线当前与既有安全合同相反：
  - `number_anchor_pipeline.py:286-313` 把同队同号且时间重叠的轨迹直接解释为 `double_box_same_player` 并合并；
  - 既有 `check_constraints.py:58-62` 将身份成员时间重叠定义为 V1 硬违规，仅允许显式人工 waiver。
- `number_anchor_pipeline.py:438-460` 的 LR attach 不检查 role、team、同帧互斥、部分号码冲突或最佳/次佳 margin；test11 的裁判 #21 错误由此被扩大。
- `read_jersey_numbers.py:127` 在 `--digits` 下忽略 `--roster`；test11 出现名单外完整读数，真实花名册未实际进入 digit prompt。
- 当前全读锁忽略单位数，且逐帧连续票被当成独立证据；输出又用球衣号码覆盖 `obj_id`，会与灰轨 ID 和跨队同号碰撞。
- 当前工作树包含大量未提交成果；实施前必须先做可恢复 checkpoint，不重写历史、不丢弃现有实验产物。

## Requirements

### R1. Preserve the current checkpoint

- 实施前记录分支、HEAD、完整 `git status`、tracked diff 与未跟踪源码清单。
- 将当前意图内源码、规范、计划和测试形成独立 checkpoint；生成物、第三方仓库、密钥不得混入。
- 不使用 destructive reset/rebase，不覆盖既有 Gold、OCR votes 或 test11 原始产物。

### R2. Build a layered Gold regression contract

- 建立一条确定性、fail-closed 的回归入口，逐场报告而不是只报总平均。
- Layer A：7 场 Gold 组件约束，验证自动合并没有跨 Gold component、没有吞掉 unknown、观察守恒且同帧身份唯一。
- Layer B：94 对干净跨时段账本，报告 wrong merge、wrong split、自动覆盖、人工队列规模和按场结果；7 个 held 只留痕，不计指标、不参与调参。
- Layer C：冻结 test11 已人工确认的最小失败夹具，至少覆盖 t17/t2/t18/t27 与同帧多位置违规。
- Layer D：test9 可复现端到端 smoke；它是开发回归，不再声称 unseen。
- 每次运行写 checksum 绑定的 manifest；输入缺失、标签混用、test10 被纳入或守恒失败时拒绝产出“通过”。

### R3. Enforce physical identity invariants before evidence fusion

- 同一自动身份在同一帧最多一个空间位置；时间重叠默认是硬冲突，不得自动解释为同人双框。
- 重复框应在上游去重或进入显式、可审计的 waiver；身份层不得用“同号”掩盖空间冲突。
- team 缺失、team 不稳定、role 不确定或轨迹疑似污染时保持 pending/unknown，不能降级为共享 `U#号码` 自动合并。

### R4. Preserve role and uncertainty

- 只有可靠 `role=player` 的观察/轨迹才允许进入球员号码锚定；`referee/staff/other` 必须排除。
- 本任务采用用户确认的保守否决门：可靠输入标签或人工 override 可直接排除非球员；现有 pose/服装规则只能作为高精度 veto，把疑似裁判降为 `role_unknown`，不得反向证明某人一定是球员。
- role 证据不足时保留 `unknown` 并进入人工队列，不得为了覆盖率默认 player；不在本任务承诺全自动高召回裁判分类。
- 所有 Gold `unknown/held/uncertain` 继续失败关闭，任何自动分数不得覆盖人工状态。

### R5. Make jersey evidence subject-owned and roster-aware

- `digits` 与 roster 必须能够同时生效；候选集按可靠 team 映射使用队级名单，不能无条件使用两队 union。
- 支持单位数的歧义安全锁：只有在可靠队级 roster 中唯一可解释时才锁，否则 pending。
- 帧票必须聚合为可审计的观察段/bout；连续帧不得宣称为多份独立证据。
- 多人纠缠、目标归属不清、号码时间线冲突时不得锁整轨，应拒读、拆段或进入人工复核。

### R6. Demote appearance LR to queue ranking

- 默认生产决策不得由 LR 单独自动 attach。
- LR 可以输出候选排序、分数和解释字段，但不得改写最终 identity。
- 若未来恢复自动区，必须另有 Gold 证明的零错区间和独立准出决策，不属于本任务默认行为。

### R7. Separate internal identity from jersey metadata

- `obj_id` 继续满足 tracks I/O 的整数兼容要求，但必须是确定性、无碰撞的内部身份/轨迹 ID，不能直接等于球衣号码。
- 单独保留 `identity_id`、`jersey_number`、`team`、`decision_tier`、`source_tracklet_id` 等字段；跨队同号与 pending tracklet 不得碰撞。
- overlay 与下游消费者在新字段存在时使用新身份键，旧输入仍向后兼容。

### R8. Keep test10 sealed and avoid scope drift

- test10 不进入开发配置、Gold 回归、阈值选择、视频目检或生成物。
- 本任务不重启学习型外观训练，不把 test3-test9 再包装成 unseen。
- 场上坐标修复不属于本任务；只保证身份输出 schema 不破坏后续 court-space 链路。

## Acceptance Criteria

- [ ] AC1：存在一条单命令 Gold 回归入口，逐场覆盖 7 套 Gold、94 对干净时序账本和 test11 冻结夹具，并输出 checksum manifest。
- [ ] AC2：所有 Gold 自动决策 `wrong_merge=0`；Gold unknown/held 观察零丢失、零自动晋升；逐场与总量守恒。
- [ ] AC3：任何输出帧中，同一 `identity_id` 的空间分离框数量不超过 1；无人工 waiver 时，时间重叠成员不得自动 union。
- [ ] AC4：test11 夹具判定 t17 为非球员且不建 #21 锚；t2/t18 不得锁/并入 #22；t27 可保留 #22 锚；当前“#22 四轨合一”必须被回归器判失败。
- [ ] AC5：默认运行中 LR 只生成排序建议，不能产生自动 attachment。
- [ ] AC6：`--digits` 与队级 roster 同时生效；单位数唯一候选可锁，歧义候选保持 pending；连续帧票以 bout 口径报告。
- [ ] AC7：输出 `obj_id`、`identity_id`、team、号码和 pending 身份均无碰撞；旧 overlay 输入仍能渲染。
- [ ] AC8：`.venv/bin/python -m pytest -q courtstate` 全绿，新测试覆盖已知失败语义而非只覆盖 happy path。
- [ ] AC9：回归 manifest 明确 `test10_opened=false`，且任何输入/输出路径均不含 test10。
- [ ] AC10：实现前 checkpoint 可恢复；实现后报告改动、验证、剩余 unknown 和人工队列规模，不把低覆盖包装成完成。

## Out of Scope

- 训练新的 ReID/时序/号码神经网络。
- 完成全自动高召回裁判分类器或训练新的角色模型；本任务只实现保守否决门和人工 override。
- test10 正式验收。
- court homography、场上坐标生成或战术层修复。
- 强行消除所有灰轨或 unknown。
