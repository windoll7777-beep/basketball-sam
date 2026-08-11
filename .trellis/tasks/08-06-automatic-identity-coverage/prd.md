# 全自动身份覆盖提升

## Goal

把“陌生 CBA 录像 → 全员连续轨迹 + 身份”重新收敛为**机器自动化主流程**：机器应自动完成绝大多数轨迹纯度判断、身份连接和号码/花名册锚定，人工只处理少量低置信尾部和提供离线 Gold，不得把“全部 pending、人工逐条确认”包装成成功。

本任务先提升身份层自动覆盖；场上坐标在身份链稳定后另接 court-space 管线。

## Background and confirmed evidence

- 2026-08-06 的安全修复消除了重叠强并、号码复用 `obj_id`、阈值下 LR 强挂等错误，但 test11 安全输出只有人工锁定的 `t27→A#22`，其余 33/34 pending。它是安全基线，不是产品终局。
- 用户明确：最终目的是尽可能由机器自动跑出球员轨迹，人工只能辅助。
- 用原视频重新执行 subject-safety crop 后，test11 的 564 个旧候选中有 316 个安全、248 个因邻人重叠被拒：
  - `t27` 保留 12 个安全完整读号，全部为 `22`，跨度 213–237；
  - `t2` 仅 7 个安全读号，完整 `22` 为 0；
  - `t18` 仅 1 个安全完整 `22`；
  - `t17` 保留 5 个完整 `21`，但用户已确认它是裁判。
- 当前 `bout_gap=15 + min_votes=2` 会把 `t27` 的 12 个一致读号压成一个连续 bout，反而无法自动锁定。该门过度保守，丢弃了本来足够强的自动证据。
- test11 的旧 team 标签有 31/34 条轨达到 top fraction ≥0.80，但 `t2/t3/t14` 明显翻转；其中 `t2` 为 A=99/B=71，人工事实是前段红衣 2、后段混入白衣 22/多人。简单 per-track 多数会隐藏轨迹污染。
- 现有 `team_cluster.py/team_cluster_v2.py` 将所有 `player` 强制二分为 A/B；test11 输入的 2240 行全部是 `cls=player`，裁判 `t17` 没有被 detector 保留下来。
- 现有 `detect_contiguous_track_drift.py` 不能直接转自动切轨：在 test3/5/6/7/8/9 六场 Gold 可判范围内，默认门产生 32 个可判候选，其中 30 个落在同一 Gold component，只有 2 个跨 component；另有 55 个在 unknown/窗口外。单独依赖颜色/team flip 会大量误切。
- 已有手工特征 LR 是可复用的机器证据，但只能在 purity、role、team、时间互斥和号码约束满足后进入全局指派；旧的逐轨最近锚 attachment 已被 test11 证伪。
- test3–9 的 7 套双审 Gold 共 137 component/7896 observation；temporal ledger 共 101 对，其中 94 clean、7 held。它们可用于 game-disjoint 开发和回归，但不能冒充真正 unseen。
- 外部体育 MOT 研究将错误拆成一条轨混入多人（mix-up）和同一人被切成多轨（cut-off），支持“在线短轨不动、离线先切后连”的架构；但公开 GTA 依赖 SportsMOT OSNet/DBSCAN，必须先在本项目 Gold 上做候选基准，不能直接搬阈值。
- 公开号码识别研究同样要求 legibility、main-subject filtering 和 uncertainty-aware tracklet aggregation，支持 subject-safe 方向，同时否定简单逐帧票数或固定 bout 数等价于独立证据的假设。
- 项目已有 court-space 管线；可靠场上位置可以在身份未命名时作为关联软约束，最终战术坐标输出仍在身份链稳定后验收。
- 数据结构复核发现：7 场 Gold 的 137 个 component 全部只覆盖各自单一 `source_tracklet_key`，没有一个 Gold component 跨 raw track；94 clean temporal pair 也全部是同一 raw track 内的边界关系。因此现有 Gold 足以评估 purity/splitter，却不能诚实评估“跨 raw track connector/全局身份连接”。
- 现 Gold 行中的 `court_x/court_y` 和 `team_id` 在绑定包内均为空；team 有独立派生证据，court-space 需要另行物化并做 checksum 绑定。最初“不同 component 同帧即 hard negative”的宽松统计为 780 对，但 owner consistency recheck 证明其中含重叠重复框；加入 `IoU<=0.10` 且中心距至少 `0.50` 身高的空间互斥门后，可靠跨 raw hard negative 为 716 对。真实跨 raw same 已由 owner-single-review development Gold 补出 26 对，另有 100 对人工 different；该范围仍只覆盖冻结 feature scope，不冒充全局 unseen。

## Requirements

### R1 — Automation is the primary product metric

- 同时报告自动身份 observation coverage、component/segment coverage、pending/manual 比例，不能只报“测试通过”。
- `pending:<tracklet>`、每条 raw tracklet 各自占一个新 ID、或人工 override 不计自动身份覆盖。
- 目标是机器覆盖大多数合格观察；人工只消费机器明确拒绝的尾部。
- 覆盖率门槛必须来自 game-disjoint Gold 上 `wrong merge=0` 的 Pareto 曲线；50% 可作为阶段目标，但在基准完成前不得冒充有证据的首轮硬门。

### R2 — Preserve fail-closed safety without all-pending

- 自动区继续要求 wrong merge=0、unknown/裁判零晋升、帧内同 identity 多位置冲突=0。
- 回归器必须把“0 自动决策”标成 coverage failure，而不是 pass。
- 任何提覆盖方案都必须与 2026-08-06 安全基线做同输入 A/B。

### R3 — Recover strong automatic number anchors

- subject-safe 的完整两位读号允许通过“时间/姿态分层的一致重复证据”自动锁定，不强制要求录像中断后才算第二 bout，也不得把相邻帧原始票数当作完全独立证据。
- 门槛必须包含：完整读号、legibility/质量、校准后的置信度、一致性、时间跨度/分层、多视角或姿态桶、roster 合法、无第二完整号码、非裁判/非 outlier、轨迹纯度可接受。
- partial/单数字仍只能在队级 roster 唯一解释时使用，且不能压过冲突的完整读号。
- test11 的 `t27` 应由机器自动锁为白衣 22；`t2/t18` 不得锁 22；`t17` 不得成为球员锚。

### R4 — Team and role must be probabilistic evidence, not forced labels

- team 输出应支持 A/B/unknown/outlier 及置信度，禁止把每个检测强塞进 A/B。
- A/B 语义应由真实队级 roster 与强号码锚定向，而不是依赖 KMeans 簇编号。
- 裁判/工作人员需由 detector class、球衣/裤装 outlier、场上共现和 roster 冲突联合否决；单一“衣服暗”规则不能直接自动晋升或删除。
- per-observation team 序列用于发现污染；不得再用 per-id 全程多数覆盖变化段。

### R5 — Automatically segment impure raw tracks with multi-cue gates

- 先以相同输入对比现有 drift detector、GTA 官方 splitter 候选和本项目 multi-cue change-point 候选；基准完成前不选定生产 splitter。
- 对连续 raw track 同时使用 team posterior change、颜色/姿态区域变化、号码冲突、运动/box continuity 和遮挡强度。
- 单一 team flip 或单一颜色距离不得自动切轨。切点要保留保护带/unknown transition，观察数必须守恒。
- 阈值只能在 game-disjoint Gold 开发折上拟合；held 折只做一次评估。
- 现有 drift detector 继续作为 baseline/advisory，不得未经复验转生产自动切轨。

### R6 — Constrained global identity assignment

- 节点是通过 purity gate 的 segment/atom；边包含号码、team、role、手工特征 LR、时间互斥、图像运动连续性和可靠 court-space 连续性。
- 用离线一对一/最小费用流或等价约束优化全局求解，不再逐轨贪心挂最近 anchor，也不把不可逆 union 当默认实现。
- 同队同号、同帧互斥、号码冲突和 role 冲突必须能阻断或回滚合并。
- 后续证据推翻早期身份时，系统应自动纠偏并记录错误持续时间；人工只接自动证据仍无法收敛的尾部。
- 号码不可读时仍应尽量输出自动匿名连续身份；“未命名”不等于“未追踪”。
- connector promotion 必须至少包含真实跨 raw track 的 same/different Gold；人工切半同一 component、同一 raw track gap pair 或号码伪标签只能作为 proxy，不能冒充真实全局关联准确率。

### R7 — Evaluation discipline

- test3–9 使用 leave-one-game-out 或等价 game-disjoint 切分；不允许同场 tracklet 泄漏到调参与评估两侧。这七场属于 development benchmark，不冒充真正 unseen。
- temporal ledger 的 7 个 `held` 是因金标窗口/轨迹可疑而排除的诊断样本，不是可计分的 held-out Gold；主分只使用 94 clean，对 7 held 单列报告。
- test11 只作为已知失败夹具和实战 smoke；不据此调出一套 game-specific 常量。
- test10 继续封存，只有开发门冻结并再次取得用户批准后才首考。
- 所有报告绑定输入、配置和输出 checksum，并明确 development/held/unseen 身份。

## Acceptance Criteria

- [ ] AC1：新增自动覆盖报告，绑定 7 场 Gold、94 clean/7 held、test11，且 `test10_opened=false`；报告不得把 pending/raw-ID 保留计为自动身份。
- [ ] AC1a：新增 benchmark readiness 审计，显式区分 `purity_ready`、`connector_ready`、`named_identity_ready`、`court_evidence_ready`；当前证据应诚实显示 purity 可开发、真实 connector/named/court 尚未就绪。
- [ ] AC2：现安全基线在新口径下明确显示 test11 自动身份覆盖为 0，而不是通过覆盖门。
- [ ] AC3：test11 无人工 lock 时，机器自动锁定 `t27→白衣#22`；`t2/t18` 不进入 #22，`t17` 不成为球员身份锚。
- [ ] AC4：三路 splitter 候选在 game-disjoint clean Gold 上完成同输入基准；自动 impurity 切分只有在计分折 wrong cut=0 时方可启用，达不到则保持 advisory。7 held 只做诊断，不计入主分。观察守恒、unknown transition 和帧内互斥始终成立。
- [ ] AC5：game-disjoint 汇总中自动区 wrong merge=0、unknown/非球员晋升=0、帧内 identity collision=0；wrong split 相对冻结安全/LR baseline 严格改善。
- [ ] AC5a：在真实 cross-track Gold 建成前，任何 connector/GTA 结果必须标记 `proxy_only=true`、`production_promotion_allowed=false`，不得用公开榜单或人工切半结果填充 AC5。
- [ ] AC6：报告 `wrong merge=0` 条件下自动 observation/segment/named-identity coverage 的 Pareto 曲线；冻结 promotion 点必须严格高于全 pending 安全基线。最终覆盖门槛在开发基准完成后写回任务，不得事前用任意百分比代替证据。
- [ ] AC7：输出自动纠偏事件及 latency；无错误事件时也要写可复算的空分布，不能省略指标。
- [ ] AC8：全量测试通过，原 2026-08-06 Gold 安全回归继续通过，旧产物不被覆盖。
- [ ] AC9：未取得新批准前不存在任何 test10 读取、缓存或输出。

## Out of Scope

- 重新训练已七连失败的学习型外观路线；允许把公开预训练特征作为只读候选基准，但没有 game-disjoint Gold 收益不得晋升生产。
- 用人工逐轨标注替代自动算法；人工只可生成 Gold、核验 held 结果或处理最终低置信尾部。
- 在身份链未稳定前宣称场上坐标已完成。
- 针对 test11 写死 tracklet ID、球衣颜色或号码规则。
