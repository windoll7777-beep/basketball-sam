# 号码锚定 Gold 回归与安全修复：实施计划

## Phase 0 — Planning gate and preservation

- [x] 用户选择 role 方案 A：保守否决门 + 人工 override，不在本任务建设全自动分类器。
- [x] 对 PRD 做 convergence pass，移除已解决 open question，并将决定收敛到 R4、Out of Scope 与 design。
- [x] 用户审阅 PRD/design/implement 并明确批准进入 implementation。
- [x] `task.py start 08-06-number-anchor-gold-regression`。
- [x] 按 `trellis-before-dev` 读取 track-atoms、jersey_number、team-clustering、tracks-io 和 cross-layer 规范。
- [x] 记录 HEAD、完整 status/diff、未跟踪源码；验证无密钥与第三方生成物后建立可恢复 checkpoint。

## Phase 1 — Freeze regression inputs

- [x] 新增 7 场 Gold 回归配置，绑定各 manifest、identity components 和 component rows checksum。
- [x] 绑定 94 对干净 temporal ledger + 7 held 清单，逐场列出基数。
- [x] 新增 test11 最小私有失败夹具：t17 referee、t2 contaminated/not22、t18 not22、t27 white22、现 #22 group invalid。
- [x] 明确配置中不存在 test10，并在报告写 `test10_opened=false`。

## Phase 2 — Implement the fail-closed regression evaluator

- [x] 复用现有 JSON/manifest/checksum 工具和 `check_constraints.py` 语义，不复制一套宽松约束。
- [x] 计算 Gold cross-component wrong merge、same-component wrong split、unknown promotion、observation conservation。
- [x] 计算逐帧同 identity 多空间位置冲突；无 waiver 时任何 overlap union 失败。
- [x] 输出逐场 + 总表、manual queue/auto coverage 和 deterministic manifest。
- [x] 测试 checksum 破坏、Gold/held 混用、unknown 晋升、test10 输入、重复 identity 等失败路径。

## Phase 3 — Fix identity grouping and output IDs

- [x] 改 `assign_identities`：重叠不再自动 merge；team/role/号码/purity 缺失时保持独立 pending。
- [x] 将 overlap duplicate 处理移出 identity union，或只接受显式人工 waiver。
- [x] 改 render schema：内部唯一整数 `obj_id` + `identity_id` + 独立 jersey/team metadata；消除 jersey/raw-track/cross-team collisions。
- [x] 更新 overlay 向后兼容测试。

## Phase 4 — Fix evidence gates

- [x] 默认关闭 LR 自动 attachment；保留 rank-only proposals 与人工队列输出。
- [x] 修复 digits + roster prompt 组合与队级候选接口。
- [x] 增加单位数唯一解释/歧义保持 pending 测试。
- [x] 增加 bout 聚合与连续帧相关性报告。
- [x] 增加 crop subject-safety/多人纠缠拒读接口；号码冲突触发 suspected-impure，而非多数覆盖。
- [x] 实现 role override + 高精度 veto；疑似裁判降为 `role_unknown`，不建设全自动分类器。

## Phase 5 — Validation loop

- [x] 每个小步先跑相关单测，再跑 `.venv/bin/python -m pytest -q courtstate`。
- [x] 跑 7 场 Gold component 回归：wrong merge 0、unknown 零晋升、观察守恒、同帧冲突 0。
- [x] 跑 94 对 temporal 回归：逐场报告错并/错拆/覆盖/队列，不重新包装为 unseen。
- [x] 跑 test11 fixture 与 test9 smoke；确认 t17/t2/t18/t27 结论。
- [x] 确认所有新 manifest `test10_opened=false`，没有 test10 路径或产物。
- [x] `git diff --check`、目标文件编译、变更审查。

## Phase 6 — Handoff and rollback proof

- [x] 更新 track-atoms/jersey/team/tracks I/O 规范，删除“overlap 自动等于 double box”的错误合同。
- [x] 更新 `SESSION_HANDOFF.md`：区分测试通过、Gold 回归通过、仍 pending 的覆盖与未验证项。
- [x] 记录 checkpoint、实现 commit、验证命令、产物 checksum 和回滚点（checkpoint `3d525e1`；实现 commit `0795cc3`）。
- [x] 确认本任务没有打开 test10；未来首考前仍须单独请求用户批准。
