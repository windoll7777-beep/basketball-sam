# 号码锚定 Gold 回归与安全修复：技术设计

## 1. Design Principle

身份层首先满足物理与人工证据约束，再允许号码、队别和外观参与。证据不足的正确输出是 pending/unknown，不是低置信度全员合并。

## 2. Regression Architecture

新增一个只读现有冻结资产的回归驱动器，分四层运行：

1. **Gold component safety**：加载 7 场 `identity_components.json`、`component_tracklets.jsonl` 和 manifest，建立 `source_tracklet -> gold_component/unknown` 映射；对候选 identity 输出计算跨组件错并、unknown 晋升、观察守恒与同帧唯一性。
2. **Temporal pair decision**：复用 `evaluate_temporal_identity_pairs.py` 的 94 对干净口径，LR 只提供排序，号码安全层提供自动决策，held 列表只记录排除原因。
3. **test11 frozen failure fixtures**：把用户已确认的语义写成最小 JSON/pytest 夹具，不复制私有标签到公开输出；测试 role、subject ownership、overlap conflict 和可靠锚。
4. **test9 smoke**：使用现有 production tracklets、team、digit votes 与 demo 产物验证 CLI 接口和确定性；不作为 unseen 指标。

回归报告必须逐场输出：输入 checksum、eligible/unknown 数、wrong merge、wrong split、auto coverage、manual queue、identity collision frames、排除项和 `test10_opened=false`。

## 3. Identity Decision Data Flow

```text
raw observations
  -> role gate (player / non-player / unknown)
  -> track/atom purity gate
  -> crop subject-safety gate
  -> team confidence + team-specific roster
  -> bout-level digit evidence
  -> safe jersey lock
  -> temporal/spatial conflict graph
  -> auto identity OR pending/manual queue
  -> LR candidate ranking only
  -> unique internal ids + metadata render rows
```

### 3.1 Role gate

- 优先使用输入 `cls/role` 的可靠非球员标签。
- 用户已选择保守否决门（方案 A）：对 detector 标成 player 但 role 可疑的轨迹，先进入 `role_unknown`；接受显式人工 override。
- 复用 pose 区域特征（黑长裤/裁判服）时只允许作 veto/人工复核建议，不得用该启发式反向证明 `role=player`；全自动裁判分类器另立后续任务。

### 3.2 Subject-safe crops

- 朝向阶段除 `back_score` 外记录 pose 数、目标 pose 与 track box 的匹配、邻人重叠/距离等质量信息。
- 多人纠缠或主体不唯一的帧不进入号码投票。
- 号码时间线出现不相容证据时不以多数覆盖整轨，而是标记 `suspected_impure_track` 并交给既有 atom/边界链。

### 3.3 Bout evidence

- 将相邻连续帧聚为 bout；报告 frame votes 与 bout votes 两套数，锁定依据使用 bout/主体质量，而非把连续 30 帧称为 30 份独立证据。
- 单 bout 可提供高质量锚，但必须通过主体唯一性和无冲突门；是否要求多个 bout 由 Gold 回归选择，不能用 test10 调整。

### 3.4 Roster and single digits

- 修正 prompt 组合，使 digit-position 协议同时包含候选 roster。
- team 映射可靠时使用队级 roster；team unknown 时只允许两队 union 中唯一解释的单位数，否则 pending。
- roster 只收窄候选，不把不可读帧强制变成某个合法号码。

### 3.5 Conflict graph

- identity edge 只有在 role、team、号码、时间/空间和 purity 全部兼容时才允许 union。
- 任意时间重叠默认 hard conflict；重复框在 detector/NMS 层解决，或由显式 waiver 审计，不在 identity 层自动解释。
- 缺 team 不再落入共享 `(None, number)` 组；每条保持独立 pending identity。

### 3.6 Appearance ranking

- 保留现有特征与 LR scorer，输出 top-k anchor proposal、score、margin 和拒绝原因。
- 默认决策图不消费这些 proposal；人工接受后才作为 reviewed edge 写回。

## 4. Output Compatibility

- `obj_id` 保持整数，使用确定性内部命名空间生成；不再等于 jersey number。
- 新增 `identity_id`（字符串）、`jersey_number`、`team`、`decision_tier`、`decision_reason`、`source_tracklet_id`。
- pending 轨迹保留唯一内部 ID 与 `decision_tier=manual_review`。
- `overlay_tracks.py` 优先显示 `team + jersey_number` 或 `identity_id`，旧 schema 回退到 `obj_id`。

## 5. Preservation and Rollback

- 实现前提交/备份当前意图内工作树，记录 HEAD 与文件清单。
- 所有新回归输出写新目录，不覆盖旧 `outputs/test11-anchor/` 或 Gold 目录。
- 旧 `--attach` 行为若需保留，只能放在显式 `--unsafe-auto-attach` 兼容开关，默认关闭并在报告中标红；推荐直接将 `--attach` 语义改为 rank-only，并通过迁移说明告知。
- 任一 Gold wrong merge、unknown 晋升、同帧身份冲突或 checksum 失败即回滚该步。

## 6. Main Trade-offs and Frozen Decisions

- **安全优先**：灰轨会暂时增加，但避免错误身份污染整段轨迹。
- **Gold 复用边界**：七场可反复开发回归，但不能再作为 unbiased test；test10 保持一次性验收。
- **role 自动化范围（已冻结）**：采用高精度失败关闭和人工 override；疑似裁判只会增加人工队列，不会被自动晋升为球员。全自动 role Gold/分类另立任务。
