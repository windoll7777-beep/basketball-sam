# 全自动身份覆盖提升：技术设计

## 1. Problem decomposition

自动轨迹身份分四层，必须逐层守恒：

1. **Observation**：每帧检测框及运动轨迹，不丢观测。
2. **Pure segment**：从 raw track 中切出尽量纯的 track atom，污染保护带留 unknown。
3. **Anonymous identity**：把同一球员的多个 segment 自动连接为连续身份。
4. **Named identity**：用号码 + 队级 roster 把匿名身份命名为具体球员。

人工只在第 2–4 层的低置信尾部介入；不能因第 4 层看不清号码就放弃第 3 层的自动连续身份。

## 2. Evidence record

为每条 observation/segment 统一输出可复算证据：

```text
subject_safe / neighbor_overlap
team_posterior: {A, B, unknown, outlier}
role_posterior: {player, referee, other, unknown}
number_reads: full/partial/raw + frame + temporal_bucket
purity_change_scores: team, colour, pose, motion, occlusion
appearance_edges: LR score + best/second margin + feature availability
court_evidence: calibrated/unknown + position + uncertainty + feasible_speed
```

所有 hard decision 都保存采用和否决原因；缺失证据不以零值冒充。

## 3. Strong-anchor recovery

保留 bout 去相关作为一种特征，但不把它当唯一的独立性定义；增加 calibrated evidence 路径：

- subject-safe 完整两位读号；
- 通过 legibility/质量门并保存帧级置信度；
- 在至少若干时间桶/姿态桶中重复出现，近邻帧按相关性降权；
- 顶号一致且没有第二个完整号码；
- roster、team posterior 和 role posterior 不冲突；
- 阈值从 development folds 的 Pareto 曲线选取并冻结。

这允许 test11 `t27` 的 12/12 完整 22 成为自动锚，同时 subject-safety 会删除 `t2` 纠缠阶段的伪 22。

## 4. Team/role evidence

把现有 KMeans 二分类改为“聚类 + 拒识”：

- 只用 isolated/subject-safe observation 校准两队颜色分布；
- 输出距离、margin 和 unknown/outlier，不强制 A/B；
- 用 roster 唯一号码锚给两个颜色簇定向；
- 角色使用 detector class、裤装/躯干特征、颜色 outlier、号码/roster 冲突和共现约束联合评分；
- tracklet 层保留时间序列，不进行全程强制单队。

## 5. Impurity segmentation

先建立三路同输入 splitter bakeoff，而不是直接打开自动切轨：

- A：现有 `detect_contiguous_track_drift.py`；
- B：GTA 官方 splitter/等价复现（SportsMOT OSNet 只作候选，不预设可迁移）；
- C：本项目 multi-cue change-point（team/number/pose colour/motion/occlusion/court）；
- 候选生成可高召回，promotion 单独要求零 wrong cut；
- promotion gate 使用 Gold component/unknown transition 对候选做 game-disjoint 评估；
- 自动切点必须由至少两类独立证据支持，并通过局部稳定窗口；
- 保护带观察写 `unknown_transition`，左右 segment 使用新匿名 ID；
- 单 cue 候选继续 advisory。

当前默认 detector 在六场 Gold 可判候选上为 30 same-component / 2 cross-component，因此只能作为负基线。

## 6. Global identity graph

对 pure segments 构建约束图：

- hard negative：同帧共现、role 冲突、可靠号码冲突、可靠 team 冲突；
- hard positive：同一纯 raw segment 的连续部分、可靠同队同号且不重叠；
- soft positive：手工 LR score、跨段图像运动连续性、颜色一致性、可靠 court-space 连续性；
- anchor：通过 strong-anchor gate 的队伍号码。

优先采用离线最小费用流、约束匹配或等价全局优化，而不是逐节点最近邻或不可逆 union：

- 每个 segment 恰好分配到一个 named/anonymous/unknown 槽；
- 同一身份的时间重叠、号码/角色/队别冲突作为硬约束；
- 号码不可读时允许连接成 anonymous identity，避免把命名覆盖与连续轨迹覆盖混为一谈；
- 增量展示需要纠偏时，以同一全局问题重求解并记录 assignment change/correction event；
- 输出 deterministic identity IDs、决策 tier、证据来源和 pending reason。

## 7. Court-space as association evidence

- 最终战术坐标验收仍在身份链稳定后进行，但可靠的 homography/场上点可提前进入 identity graph。
- 只在 calibration 合格且位置不确定度可接受时计算速度/可达性；低置信或缺失坐标保持 unknown，不得作为负证据。
- 对比时必须单列 `graph_without_court` 与 `graph_with_court`，避免把足球论文结论直接外推到 CBA。

## 8. Evaluation

### Development

- test3–9 leave-one-game-out；94 clean temporal pairs 可计分。
- 7 个 `held` 是因标签/窗口可疑而排除的诊断样本，永不参与拟合，也不作为 held-out 准确率分母。
- test11 是已知 failure smoke，仅检验 t17/t2/t18/t27 合同。

### Benchmark readiness layers

- `purity_ready`：可由 137 component + 94 clean 同轨边界评估 splitter wrong cut/漏切。
- `connector_ready`：要求真实跨 `source_tracklet_key` 的 same/different Gold。当前 137 component
  都没有跨 raw track，故初始应为 false。
- `named_identity_ready`：要求 Gold component/segment 到队伍号码或真实球员的安全绑定；当前
  Gold component 包没有该标签，初始应为 false。
- `court_evidence_ready`：要求 Gold observation 上有 checksum-bound、带有效性 provenance 的
  court-space；当前绑定包 `court_x/court_y` 全空，初始应为 false。
- 人工切半 component、同 raw track gap relation 和自动号码伪标签可用于 proxy/unit bakeoff，
  但报告必须固定 `proxy_only=true`，不能开启 production promotion。

### 首版真实 cross-track review scope

- 只在现有 simultaneous benchmark 已物化确定性特征/复核帧的 96/137 个 Gold component
  上建首版候选，避免重新抽帧时改变冻结输入。
- 候选全集为跨 `source_tracklet_key`、Gold component 时间段不重叠、两侧至少 8 个确定性
  特征样本的全部 pair，共 138 对；不是 LR top-k，因此 LR 分数不能制造候选召回假象。
- team 质量尚未过门，故 team posterior 只决定盲审顺序，不作为候选硬过滤；138 对中
  75 对同队、62 对异队、1 对 team unknown。
- “不同 component 同帧”不能直接当 hard negative，因为 tracker 可能对同一球员产生两个重叠框。
  逻辑负样本必须同时满足 `IoU<=0.10` 与中心距至少 `0.50` 个平均框高；该修正把 780 对
  unfiltered 同帧 pair 收紧为 716 对 spatially separate hard negative。
- 公开页隐藏 game/raw/component/team/LR/frame 编号和 source path；人工只回答
  `same_identity/different_identity/uncertain`。
- 用户在 2026-08-07 明确批准本轮 connector development Gold 使用单 reviewer。该层必须命名为
  `owner_single_review`，不得伪称 independent dual review；`uncertain` 永久排除，且同一人关系
  做传递闭包后不得包含 reviewed different 或同帧 hard negative。若有冲突，只让同一 reviewer
  对冲突 closure 中的 same edges 做盲重审，内部冲突归零后才可计分。
- 最终 owner Gold 为 26 same / 100 different；10 个 owner uncertain 与 2 条仍造成空间互斥
  传递冲突的 same edge 保持 excluded。不得为了扩大样本把 excluded 自动改标签。
- 该包只声明 `candidate_universe_complete_within_frozen_feature_scope=true`；41 个没有现成
  确定性特征证据的 component 及时间范围相交但无同帧 Gold 的 pair 仍未覆盖，所以
  `global_candidate_universe_complete=false`，不得据此直接开启 production connector。

### Metrics

- safety：wrong merge、unknown/non-player promotion、同帧 identity collision；
- completeness：wrong split、自动 observation/component coverage、pending/manual ratio；
- convergence：correction latency median/p95、同时未解决冲突峰值；
- integrity：observation conservation、unknown-transition rows、checksum。

### Coverage promotion

- 先扫描阈值并输出 `wrong merge / wrong split / automatic coverage` Pareto 曲线。
- `wrong merge=0` 是硬约束；覆盖率 promotion 点在 development benchmark 完成后冻结。
- 50% 仅保留为产品阶段目标，不是首轮 bakeoff 的预设验收常量。

### Promotion order

1. 冻结输入与三路 splitter/global-association bakeoff 合同；
2. strong number anchors；
3. team/role reject option；
4. purity splitter 候选评估；
5. constrained global graph，并对 court-space 做消融；
6. test11 smoke；
7. 用户另行批准后才允许 test10 首考。

## 9. Rollback

- 保留 `0795cc3` 安全实现和 `69a8e6f4...a223e9` 回归报告为 baseline。
- 新输出全部写版本化目录，不覆盖 Gold、旧 votes 或 `outputs/test11-anchor*`。
- 任一 promotion gate 失败，默认继续使用 fail-closed 基线；不得用降低安全阈值伪造覆盖提升。
