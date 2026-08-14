# 全自动身份覆盖提升：实施计划

## Phase 0 — Freeze automation baseline

- [ ] 绑定 `0795cc3` 安全实现、7 场 Gold、94 clean/7 held、test11 原视频/tracklets/team/votes checksum。
- [ ] 新 evaluator 正确报告 test11 自动覆盖=0、人工覆盖=1/34、pending=33/34。
- [ ] 明确 pending/raw track identity 不计自动身份覆盖，确认 `test10_opened=false`。
- [x] 明确 7 held 为 questionable diagnostics，不计入 held-out 主分；test3–9 全部标记 development benchmark。
- [x] 输出零错并 Pareto 扫描合同，删除无实验依据的首轮 `coverage>=50%` 硬门。
- [x] 新增 benchmark readiness 审计，分别报告 purity/connector/named/court evidence 是否满足生产评估条件。
- [x] 将 test5–9 v46 advisory court 包按 `(shot_id, tracklet_id, frame_idx)` 精确绑定
  Gold observation；3832/4704 个已匹配 Gold observation 有可用 inside court 坐标，
  5 场覆盖使 `court_evidence_ready=true`。outside/unknown 不计可用坐标，也不作负证据。

## Phase 1 — Candidate bakeoff and missing-Gold contract

- [x] 盘点 Gold component、temporal clean pairs、MOT tracklets、手工 LR 特征和 court-space 产物的共同键/schema。
- [x] 证明现 137 Gold component 不跨 raw track、94 clean pair 都是同轨边界；禁止把 purity Gold 冒充 connector Gold。
- [x] splitter 定义三路同输入候选：现有 detector、GTA splitter、multi-cue change-point。
- [x] connector 定义三路 proxy 候选：当前 LR/结构基线、GTA connector、
  LR+number/team/role/court 约束图；真实跨轨 Gold 建成前全部固定 `proxy_only=true`。
- [x] GTA connector 已用官方 repo commit `e4d5cc4`、官方 SportsMOT OSNet 权重和原始
  `refine_tracklets.py` 距离公式做隔离实验；SportsMOT 0.4 只列迁移负基线，不复制为 CBA
  阈值，不安装/覆盖项目环境。官方 splitter 的 full-track 实验也已在同一冻结来源上完成。
- [ ] 每一路输出相同的 wrong merge、wrong split、wrong cut、observation/segment/named coverage 与 checksum。
- [x] 设计并冻结首版真实 cross-track Gold 候选：96/137 个有既有确定性特征证据的
  component 上，枚举全部跨 raw、时间段不重叠 pair 共 138 对；team/LR 只排序不筛选，
  模型不得回填 Gold。
- [x] 完成 owner blind review A：138/138，29 same / 100 different / 9 uncertain；原始导出
  byte-for-byte 保存并校验。
- [x] 按用户 2026-08-07 批准的单 reviewer development-Gold 口径完成 11 对 consistency
  recheck；修正同帧重复框假负样本（780 unfiltered → 716 spatially separate），冻结 26 same /
  100 different，排除 10 uncertain + 2 unresolved conflict edge，最终 internal conflict=0。
  review tier 固定 `owner_single_review`，不得声称 independent dual review。
- [x] 正式 checksum 绑定并运行现有 connector bakeoff：冻结 visual LR、team reject 消融、
  LOO visual 阈值、LOO multi-cue LR、hard-negative constraint graph、结构规则；pairwise 与
  identity equivalence closure 分开计分，防止传递闭包把 4 个直接 wrong merge 隐藏成 6 个。
- [x] GTA 后形成新的 **post-Gold development candidate**：原 6-edge frozen visual+team
  分支，OR 3 条同时满足 GTA development zero-merge threshold、visual natural boundary `<0`、
  team 非 opposite 的补充边；direct 8/26、closure 9/26，当前 scope wrong merge=0。
  该组合明确是看过当前 Gold 后选出的下一考候选，不冒充 pre-frozen/unseen，不授权 test10。
- [x] readiness 已绑定 owner-single-review cross-track Gold manifest 与 reviewed ledger：
  26 same / 100 different / 12 excluded，`real_cross_track_connector_ready=true`；同时保留
  `global_candidate_universe_complete=false`，只授权冻结 feature scope 的 development
  connector 评估，不冒充全局 production coverage。

## Phase 2 — Strong number evidence

- [x] 新增显式 strong-number 模式：subject-safe full reads 联合 pose back-score/box-height
  质量门、时间跨度、固定时间桶和 Wilson 一致性下界；不再强制等待离场重入，legacy bout
  仍保留为可回放旧模式。Wilson 只表示重复读号一致性，未冒充 named-Gold calibrated accuracy。
- [x] 输出 full/partial、完整号码冲突、质量拒绝原因、时间跨度/桶覆盖、team roster 合法性、
  team 稳定度和自动 observation/tracklet coverage。
- [x] test11 无人工 override 候选回归：仅 t27 自动锁 `A#22`；t2/t18 不锁 22；t17 因
  完整号码冲突、低一致性下界和 A 队 roster 冲突自动阻断。2240 observation 中自动覆盖
  70（3.125%），33/34 tracklet 仍 pending，连续 3 次逐字节一致。
- [ ] t17 的 referee 角色仍未被模型自动识别；当前是号码/team-roster 证据阻断，不能冒充
  role classifier 已完成。补 game-disjoint named-number/role Gold 后再校准 confidence。
- [ ] 在 game-disjoint Gold 上选择零错并阈值，不使用 test11 track ID 常量。

## Phase 3 — Team and role reject option

- [x] 建成 test11 development candidate：逐 observation 保留双分量 GMM posterior，并输出
  A/B/unknown/outlier；track summary 不再反写覆盖逐帧序列。2240 observation 全守恒，
  2090 accepted / 150 outlier；track 为 16 accepted / 11 outlier / 4 suspected transition /
  3 unknown。
- [x] 用 strong-number 的 t27→A#22 自动定向颜色簇；只有单队锚时明确记录 opponent
  complement inference；无锚单测固定 `cluster_only + team=unknown`，不冒充 A/B 语义。
- [ ] 联合 detector、pose 区域、颜色 outlier、roster 冲突生成 role evidence。
- [x] test11 已记录 t17：12 observation 中 8 outlier、4 A，track outlier fraction=0.667，
  自动进入 role/team reject option；但当前只叫 `non_player_or_colour_model_outlier`，不宣称
  已自动分类为 referee。t2 保留 A(90)/B(73)+7 outlier 的时序变化并标 suspected transition。
- [ ] 缺少 game-disjoint true team/role Gold；GMM posterior 不是 team correctness calibration，
  当前 candidate 固定 production promotion disabled。

## Phase 4 — Splitter bakeoff and purity promotion

- [x] 建立现有 drift detector 的 Gold baseline（包含 30 same-component / 2 cross-component / 55 unknown-or-outside 复核结果）。
- [x] 以完整 7 场 7896 observation / 144 raw track 运行 GTA 官方 splitter：官方默认
  在 137 个纯 Gold component 中切碎 36 个（2084 observation 偏离组件多数簇），LOO
  严格门仍在 test6 切碎 1 个 component/12 observation；因此只保留 advisory，不晋升。
- [x] 完成 exact-frame multi-cue 全扫描：7896 observation、144 raw track、7270 相邻边界；
  加入 OSNet anchor/window、固定躯干颜色、YOLOv8m pose 肩胯区域颜色、team change、号码诊断、
  motion/box continuity 与 occlusion。895 张实际消费源帧逐张 SHA256 绑定；pose 有效
  7855/7896，缺失保持 missing；pair-only 号码证据明确禁止用于 full-track scan。
- [x] 完成 7 场 leave-one-game-out gate：通用 grid 为 3 wrong / 1 true；满足独立证据定义的
  OSNet+双颜色结构门为 1 wrong / 1 true；相关的双颜色门虽为 0 wrong / 1 true，但
  evidence-independence gate 失败。全 development 事后 strict 点为 0 wrong / 2 true，
  仅冻结作下一 unseen candidate，不冒充 LOO，自动切分继续关闭。
- [ ] 自动切轨保持 observation conservation，保护带写 unknown transition。

## 商用效果总路线

- [x] 将此前多轮调研与商讨统一固化到 `research/2026-08-13-commercial-effect-roadmap.md`：覆盖 detection audit、visible-instance、遮挡图、SAM2Long式多路径、双向SAM2、mask-guided part ReID、hard constraints、全局one-to-one、anonymous/named分层、court advisory与未来CBA detector训练门；每项明确已完成/未完成及独立验证门，避免“记录过”被误解为“已经实现”。

## 当前窗口（2026-08-14 hold 身份状态机）

- [x] 把 P11 非人、P09 换窗不断号、不发 P14/P15、合框不双占、分开后才接回、
  长冻框不画 收成 `hold_identity_state_machine.py`，合成测试 10 绿。
- [x] owner 目视 v11：仍满场闪。机器计数不能当修好。对照继续是 hold v2。
- [ ] 下一任先做 SAM 有框 vs 画出 的逐帧诊断，再改渲染 hysteresis；不要再开补丁片循环。
  详见 `research/2026-08-14-hold-identity-state-machine.md`。

## Phase 5 — Constrained global identity graph

### Phase 5A — Occlusion-safe memory and delayed reacquisition

- [x] 固化遮挡复位方案：复用现有 overlap appearance-freeze guard，以 SAM2Long 式
  top-K pathway、LOMM 式 new/reappearance 分流、SLAM 式 component consistency 作为
  首版结构；`no_assignment` 必须是候选，遮挡期禁止更新 identity memory。
- [x] 首版已将 same-class bbox overlap 附近的 track end 物化为 checksum-bound
  `occlusion_events.jsonl`：test3–9 共 307 个 dormant event；每个事件固定
  `memory_update_allowed=false` / `identity_decision=pending`。SAM quality 与更细状态仍待接入。
- [ ] 为每个 dormant end 枚举完整 reacquisition candidate universe，并保留
  `new_anonymous/non_player/pending/no_assignment`，缺失 court/appearance 不过滤。首版已完成
  同 shot、冻结 gap window 内全部 later track start + `no_assignment`：共产生 2122 个候选，
  其中 307 个显式 `no_assignment`，身份决策为 0；`new_anonymous/non_player` 需在下一层
  role/open-set hypothesis 中显式拆分，不能在本层凭 bbox 猜。
- [x] 实现首版 10/20/30 observation top-K delayed motion replay，与 immediate motion 做
  同输入 ranking A/B，并绑定 component Gold + owner connector Gold。307 event 中只有 5 个
  含 reviewed same、14 个含 reviewed different、290 个没有可判 connector Gold；immediate
  与 delayed 均 top1 same=4/5、top2 contains same=5/5，延迟 motion 本身没有增益。所有
  307 event 仍保留 `no_assignment`，自动身份决策为 0；下一步需接 visual/number/team/role
  后再校准 pending/confirmation latency，不能用这 5 个 event 晋升。
- [ ] 接 spatial/number/team/role component-level cannot-link；任一冲突保持 pending，
  不可逆 union 不进入默认实现。
- [ ] 做 bbox overlap / SAM-mask clean memory / pose-part appearance 消融；训练新模型前先
  验证现有视觉证据是否能降低 identity takeover。首个 frozen visual 子范围已完成：仅
  36/1815 个真实候选有现成 appearance，但 5 个含 reviewed same 的 event 上 available-subset
  top1 从 motion 的 4/5 提到 5/5，且无 reviewed-different top1。该结果只证明方向值得继续，
  下一步必须补齐 subject-safe clean appearance，缺失值继续保持 pending，不能按负证据处理。
  已完成全候选 label-free clean appearance request 物化：以其他 player symmetric IOA `<0.15`
  为 clean gate，source 从最近 120 个 observation 取最多 5 个 clean memory sample，target 从
  首 30 个 observation 取最多 5 个 confirmation sample。1815 个真实候选中 1263 个
  （69.6%）两侧均可请求特征，共去重为 1512 个 sample；其余不补造、不判负，继续 pending。
  1512 个 sample 已在 bb198 完成 YOLO pose + frozen KPR。首次 test4 错用了全场 mov，
  导致 pose missing=417/822；经追查 production tracklets 实际绑定 checksum 已确认的
  `cba_test4_shot4.mp4`，纠正后 pose missing 降到 21/822、平均 quality 0.158→0.630。
  最终 1263 个 available candidate 中，4 个 event 同时含 reviewed same 与可用 clean
  appearance，top1=4/4、top2=4/4、reviewed-different top1=0。方向有效但 Gold 样本太少，
  仍不接 production、不调阈值，继续保持 pending。pair-level same-vs-reviewed-different
  AUC=0.798，且分数区间明显重叠，确认不能从当前 4 个正例推出全局阈值。
- [x] 生成 owner 遮挡复位盲审包：每场优先覆盖高 top1 similarity 与小 top1/top2 margin，
  仅选择尚未覆盖的 unknown pair；test3–8 各 10 例、test9 5 例，共 65 例。公开页面只含
  左右证据图与匿名 review_id，不含 game/frame/raw ID/KPR score/Gold relation；所有私有
  映射和 crop 均 checksum-bound。该包是 candidate-only owner review，尚非 Gold。
- [x] 完成 Hermes 飞书交互卡片闭环与 65/65 owner 作答：按钮回调逐题原子保存，稳定绑定
  同一 operator 与 package SHA；25 same、20 different、20 uncertain。finalizer 验证连续
  65 revision、完整 review_id 覆盖和单 operator 后，冻结 45 个确定关系为 development-only
  owner-single-review Gold；20 uncertain 继续不可评估，且所有 relation 禁止推断 player/referee role。
- [x] 在 45 个 owner development 确定关系上固化零错门诊断：KPR top1+`score>=0.76`+
  opposite-team reject 为 18/25 same、0/20 wrong merge；KPR top1+`margin>=0.1`+
  motion `<=1.0` 同样为 18/25、0 wrong merge。两条独立门取交集为 14/25、0 wrong merge。
  三者都看过当前 development Gold，仅可冻结为下一 unseen 候选，production decisions 仍为 0。
- [ ] owner 在下一批 44 题 label-unseen 盲审中发现单个大框罩住多人的实例输入错误；44/44
  已答（6 same / 12 different / 26 uncertain），但冻结门计分前必须先把 merged detection、
  NMS 误删、双框污染和完全遮挡分层。现 overlap/mask gate 只能拒绝污染并冻结 memory，
  尚无单框多人拆分、front/back 遮挡图或独立 visible mask。完整诊断与训练判定门见
  `research/2026-08-12-crowded-instance-recovery-gap.md`。
- [x] 第二批冻结门 label-unseen 确认完成：排除 26 个 owner `uncertain` 后，18 个确定关系
  为 6 same / 12 different。冻结 KPR top1+`score>=0.76`+opposite-team reject 命中
  6/6 same、拒绝 12/12 different、wrong merge=0；margin+motion 门与两门交集均命中
  4/6 same、拒绝 12/12 different、wrong merge=0。该结果确认冻结门在小型 label-unseen
  scope 上未破零错，但 merged-box 质量未分层且样本仅 18，仍不授权 production 自动合并。
- [x] 将 26 个 uncertain 的拥挤诊断固化为 checksum-bound advisory evaluator：局部 RF-DETR
  player box 与独立 pose skeleton 做一对一 IoU 匹配，并要求同一证据侧至少 2 帧重复；
  16/26 有 repeated multi-instance proposal，10/26 证据不足。所有 event 仍固定
  `automatic_split_allowed=false` / `identity_decision=pending`；该 selection 看过 owner
  uncertain 且两模型可能共同误检篮架/碎片，不能冒充拆人准确率或直接送 tracker。
- [x] 在上述多人提案上追加原轨时序运动支持：绑定 candidate manifest 与逐场 production
  tracklets，要求产生重复多人证据的一侧至少 3 个 observation、中心轨迹跨度至少 0.2 个
  中位身高。26 个 uncertain 分为 11 个 high-priority temporal multi-instance、5 个只有
  RF+pose 重复证据、10 个证据不足；仍全部禁止自动拆分。该 motion span 只能排除部分
  静止篮架/碎片，不证明提案中的两个框都是完整真人。
- [x] 对 11 个 high-priority case 运行 SAM2 base-plus 双实例可见 mask 诊断：每个实例用
  匹配的 RF box 提示，并把另一 pose box 中心设为负点；11/11 均产生非空 mask，10/11
  mask overlap<0.25。但逐图可见相当一部分只是把相邻独立人员、广告/篮架碎片分别分开，
  “两个低重叠 mask”不等于原大框成功拆出两名球员。结果冻结为 owner quality pending，
  不回灌 tracker、不更新 appearance memory。
- [x] owner quality 11/11：4 真双球员、6 假第二实例、1 uncertain，确认瓶颈在 proposal/
  初始 bbox 而非 SAM2 抠图。RTX 3060 Ti 事件旁路 warm benchmark 为约 234ms/event；完整帧
  SAM2 encode 约 143ms，与 ROI encode 约 137ms 接近，支持改为完整帧 mask+bbox repair。
- [x] 将 4 个 owner 确认真双球员案例映射回完整原帧做 SAM2 visible-mask bbox repair；owner
  复核仅 1/4 两框都完整，3/4 至少一框仍不完整。结论：完整帧解决 crop 截断，但 visible
  mask 的 bbox 天然不能补出被前景球员遮住的不可见肢体；不能把 visible bbox 当完整人物框。
  下一步必须把 visible mask 与历史完整框/pose 身体比例联合为 advisory amodal bbox。
- [x] 按 owner 质疑重跑真正的完整帧 point-only SAM2：旧 RF box 只用于关联两套 pose，未
  传给 SAM2；每人用自身 13–17 个关键点正提示、另一人关键点负提示。4/4 SAM score 接近
  0（最高 0.039），产生整片球场巨型 mask 或单像素 mask，方法证伪。说明拥挤全帧中仅靠
  通用 pose 点不能定义实例边界；后续不能在“旧紧框”和“完全无空间先验”之间二选一，
  应从遮挡前 clean mask 做 SAM2 video propagation，或使用历史框/pose生成的宽松空间先验。
- [x] 对 owner 指出的长传播串人做固定轨迹短窗对照：不再按邻近 pose 临时选人，而以
  production tracklet ID 在目标帧前/后 5 帧初始化，分别正向/反向传播到目标帧。4 例中
  1 例在输入 tracklets 已退化为单轨，明确 unavailable；1 例仅具备反向 seed；2 例具备
  双向 seed，目标帧同实例 forward/reverse mask IoU 分别为 `[0.980,0.731]` 与
  `[0.973,0.984]`，且双实例 overlap 为 0。视觉上短窗显著减少跨人漂移，但该 4 例是
  label-informed development scope，仍固定 `automatic_split_allowed=false` / pending；
  单轨 collapsed case 证明真正上游缺检测时，SAM2 后处理无法凭空恢复第二条身份轨迹。
- [x] 按 owner 指出的“第二行紫色罩两人”增加单 mask 人数诊断：在目标完整帧独立运行
  YOLO pose，每套骨架需至少 4 个 conf>=0.25 关键点且至少 35% 落入 mask 才计入。
  指定案例的紫色 mask 在正向和反向均命中 2 套骨架（`[1,2]`），因此即使双向 mask
  IoU 为 0.731、两个彩色 mask 互不重叠也必须判 `multi_person_mask` 失败。其余可运行
  两例为 `[1,1]`；样本过小且 pose 会漏检，仍不授权自动拆框。正式门必须同时要求
  direction agreement、跨 mask 一对一 pose assignment、每 mask 恰好一人，否则 pending。
- [x] 将单帧 containment 扩展为传播全路径逐帧门：两例在全部可传播帧保持“两个 mask
  各命中一套且 pose index 不重复”；owner 指出的失败例正向在 source frame
  `775/776/777/780` 不通过，反向在 `779–785` 连续不通过。失败覆盖 seed 附近，证明并非
  只在中途串人，而是 track bbox 初始化已经含多人。该路径门只能拒绝明显污染，不能因
  pose 漏检而把 pass 当成功；自动授权仍为 false。
- [x] 对唯一 `unavailable_collapsed_to_one_source_track` 案例回到检测端诊断：production
  frame 351 只有 track 33，但完整帧 pose 经同骨架 NMS 后得到 3 个 proposal；与完整帧
  RF-DETR 类别交叉后，1 个高置信 referee 被拒绝，剩余 2 个各有 13/17 个可见关键点的
  player proposal，证明本例并非完全没有第二人视觉证据，而是 production NMS/tracker
  没有保留独立实例。结果只生成 advisory proposal，不创建第二 identity、不回写 track。
- [x] 将 collapsed 案例改为“左侧旧单框 / 右侧双 proposal”展示，避免把对照框误读为
  第三个人；并从 frame 351 对两套 pose proposal 双向做一对一位置关联。frame 349–357
  可维持两候选，但回到 frame 348 时第二分支接到篮下 referee，说明纯空间关联仍会串角色。
  必须逐帧施加 role consistency 并在首个冲突处截断，不能据此创建第二 production track。
- [x] 实跑逐帧 Pose×RF-DETR role gate：在 frame 348–357 对每套 pose 分别计算 player 与
  referee 的 IoU×score 支持，只有 player 支持更强才进入二轨关联。门控后 frame 349–357
  可维持两条一对一候选链（最大关联 cost 0.357，最小 best/second margin 0.269）；到 348
  只剩 1 个 role-consistent player proposal，因此确定性截断，而不是接上裁判。该结果只
  界定匿名双人候选的可见区间，仍不创建 identity 或 production track。
- [x] 将完全相同的 Pose×RF role gate 和一对一关联应用到其余 3 个 owner 确认真双人案例，
  均在目标前后各 6 帧（13 帧窗口）无角色冲突/歧义截断；逐例最大关联 cost 为
  `0.399/0.730/0.328`，最小 best/second margin 为 `0.472/0.109/0.732`。可见双人短链
  不是单例现象，但候选池每帧仍有 3–9 个 player，且部分 pose bbox 只覆盖身体局部；
  因此只证明短窗归属候选可维持，不证明 proposal bbox 完整或可替换 detector 输出。
- [x] 对最明显的局部 pose bbox 做完整度补全对照：visible 高 71px、历史完整框高 137px，
  直接按历史身高向下拉到 y=384 会侵入邻人区域，方法证伪。该骨架双髋/双膝置信均
  `>=0.558`，双踝 `<0.25`，改用髋→膝方向外推缺失脚踝，得到姿态感知 advisory bbox
  `[530.1,257.1,610.5,355.2]`。该框只作可视化候选；未有 amodal Gold，仍禁止自动修框。
- [x] 将同一姿态完整度门扩展到 3 例全部 13 帧双人链，共 78 个 person-frame：仅 1 个
  满足“髋膝可靠且脚踝缺失”而触发外推，但外推后的 bbox 又包含另一套 pose 至少 4 个、
  占其可见关键点至少 35%，判 contamination；其余 77 个不触发补全。最终安全有效的
  amodal candidate 为 0/78，证明姿态外推只能提出候选，不能在当前拥挤样本自动修框。
- [x] 停止已证伪的自动补框路线，将 4 个 owner 确认真双人事件整理为 CBA 拥挤检测标注
  seed pack：按事件抽取 19 张、至少 38 个球员实例；标注合同要求 touching players 分实例
  的 visible bbox+mask、player/referee 类别、前后遮挡顺序（允许 unknown）、clip 内匿名 ID，
  不要求猜 amodal 身体。该包 label-informed 且帧高度相关，固定 `training_allowed=false` /
  `evaluation_allowed=false`，只能试运行标注规范，不能训练或报告 detector 准确率。
- [x] 进一步建立事件级拥挤检测池：完整覆盖现有 26 个独立疑难事件、6 场比赛，每事件
  恰取 1 张完整代表帧，避免连续帧数量冒充样本量；构成为 high-priority 11、repeated 5、
  insufficient 10，保留既有 4 真双人、6 假第二人、1 uncertain 和 15 未标事件。假 proposal、
  referee/staff 干扰必须作为 hard negative，不可只留成功案例；盲标 UI 不显示既有 owner
  provenance。标注未完成且无 game-disjoint split 前，训练/评估继续关闭。
- [x] 对事件池中 15 个未标事件完成 owner 飞书盲审分流；审核包只显示黄色目标区域，按钮为
  `true_multi_player / single_or_false_proposal / referee_or_staff_interference / uncertain`，
  不显示 mining class、模型分数或既有标签。2026-08-13 已生成 15 题 checksum-bound 包并
  发送飞书开始卡；提交 binding/coverage 均完整，结果为真多人 0、单人/假候选 5、裁判/
  场外干扰 5、看不清 5。新增实例精标事件为 0；uncertain 原样保留，不转负样本。
- [x] 用 26 个已审事件回算 mining yield：high-priority 为 4 true / 6 false / 1 uncertain
  （confirmed-positive yield 36.4%），repeated 为 0/5/0，insufficient 为 0/5/5；全部 4 个
  confirmed positive 均在 high-priority。后两档在出现新独立信号前停止人工出题。对
  high-priority 加逐帧 Pose×RF role consistency 后保留 4 true，同时排掉 2 false，但仍有
  4 false+1 uncertain，yield 仅到 4/9；小样本且已看标签，不冻结为正式阈值或准确率。
- [x] 启动与“轨迹消失/复位”独立的 box-inflation 挖掘：在 test3–8 扫描同轨 bbox 相对
  中位宽高的膨胀（width>=1.45x、area>=1.55x、aspect>=0.48），排除既有事件±20帧并做
  时序/跨轨事件去重。27 个候选经 Pose×RF role、同框关键点 containment 和 5 帧重复门后
  得到 10 个新事件；所有阈值在 owner 看题前预设。飞书盲审结果为 6 个确实多人、4 个
  单人/假候选（confirmed-positive yield 60%）。owner 进一步指出“多人”并不等于两个完整
  人体，可能是一个完整人加另一个人的局部；因此原事件标签保持不变，6 个正例另开可见程度
  二级盲审，区分 `two_or_more_substantial_people / one_full_plus_partial_person /
  incidental_fragment / uncertain`。二级盲审完成：5 个为至少两人主体，1 个为一整人加
  局部第二人，无零碎肢体或 uncertain。5 个主体案例只获得进入独立 visible-instance 标注
  阶段的候选资格；当前仍无逐实例 Gold，所有事件继续禁止训练、评估或生产改动。
- [x] 对上述 5 个主体案例生成逐人 visible mask proposal 预检：在完整原帧上以去重后的
  role-consistent pose bbox 提示 SAM2，并用其他 proposal 中心作负点；按“pose bbox 至少
  35% 位于原 production 框内”保留，得到每例 `2/3/3/2/3` 个候选。已发送飞书 5 题，
  owner 只判断“全部拆对 / 漏人 / 重复或框错 / 看不清”，结果 5/5 目标帧均选全部拆对。
  该结论仍不冒充人工 visible-instance Gold；已从目标 mask 向前后各传播 2 帧，形成 5 个
  事件、25 帧时序预检包，再审“稳定正确 / 罩到非人 / 串人混罩 / 看不清”。未通过案例
  保持 pending，禁止自动拆轨。owner 将 5/5 均判为五帧稳定正确；独立的一对一 pose
  containment 门（每 mask 恰好命中一套骨架且 mask 间不复用）只让 3/5 全五帧通过，
  `test6:f137` 的第三 mask 在 4/5 帧无可靠骨架，`test8:f68` 的后两 mask 多帧命中重复/
  多套骨架，二者继续 pending。通过的 3 事件形成 15 帧、35 instance-mask 的
  `owner_reviewed_auto_visible_mask_seed`，仍明确 `instance_gold=false`、禁止训练和生产回写。
- [x] 将上述保守 seed 转为可消费的 crowded-instance advisory sidecar：逐 mask 校验非空、
  路径边界、安全 manifest 和唯一 `(game, frame, anonymous_local_id)`，再确定性导出
  `visible_bbox_xyxy`、mask archive/key、匿名局部 ID 与 `identity_status=unknown`。实跑输出
  3 事件/15 帧/35 个 advisory instance；不写 global identity，不替换 production tracklet，
  `identity_assignment_allowed=false`、`instance_gold=false`、训练/评估/生产继续关闭。v2 进一步
  checksum 绑定 owner event ledger，并把每个实例关联回 `source_tracklet_id`；与 test3/test4/
  test7 production tracklets 核对无缺失，15 条原合框 observation 旁路暴露为 35 个匿名实例
  hypothesis（净增 20），但不将该数字解释为 detector recall 或身份准确率。
- [x] 将 crowded advisory 消费为短窗匿名 track atoms：同一 `anonymous_local_id` 必须绑定
  单一 game/candidate/source track，且帧严格连续；3 个事件最终形成 7 条五帧匿名 atom、
  共 35 observations。全部固定 `identity_status=unknown`、`identity_component_id=null`、
  `identity_eligible=false`，只证明局部连续人体实例可被结构化消费，不等于全局匿名身份
  功能完成，也不允许与 named identity 自动合并。
- [x] 在不改模型/阈值的前提下，把 3 个安全匿名事件从目标±2帧扩至±10帧，并逐帧应用同一
  mask-to-pose 一对一门，遇到首个失败即截断。最大连续安全候选区间分别为 11/13/16 帧
  （原先均为5帧）；只把这些连续区间发送飞书 3 题扩展复核，不展示 pose gate 结果。
  owner 通过前不扩充正式 advisory atom，区间外即使稍后重新通过也不跨失败点拼接。
  owner 已将 3/3 扩展段判为稳定正确；固化后仍为相同 7 条匿名 atom，但覆盖从 15 帧/35
  observations 增至 40 帧/93 observations（+58），每条 atom 保持单一来源轨迹且连续。
  扩展结果仍是 owner-reviewed automatic mask seed，不是 pixel Gold 或 named identity。
- [x] 对扩展匿名 atom 建立 front/back 遮挡图：预先按区间内最大 visible-bbox IoU>=0.10
  选择 4 个 pair，展示最重叠帧及相邻时序，仅询问 A在前/B在前/无明确互挡/看不清。
  该标签只描述局部可见层级，不推断身份；`uncertain` 原样保留，不用于调整 mask 或扩框。
  owner 结果为 3 条明确 A在前、1 条无明确互挡、0 uncertain；转换为 3 条有向 front→back
  edge 和 1 条无向/无结论 pair，逐事件 cycle audit 为 0。manifest 固定禁止 identity inference
  与 amodal completion，避免把“谁在前”误当作“被挡身体应该长到哪里”。
- [x] 将匿名 atom 与遮挡图合成统一 crowded-scene advisory：匿名 atom 明确携带稳定的
  `anonymous_local_id`，joiner 校验两个端点必须存在且属于同一事件，再映射为内部唯一
  `anonymous_track_atom_id`。正式 sidecar 汇总 7 atoms/93 observations/4 occlusion pairs，
  其中仅 3 条可作 depth order；所有 edge 均禁止 identity inference 和 amodal completion。
- [x] 冻结 box-inflation 首段为正式候选构建器，并在未参与该阈值开发的 test11 首考：
  2240 条 production observations 触发 87 帧/27 时序 cluster，按预设每场最多 5 事件后保留
  5 个；单帧 Pose×RF 保留 3 个，但固定“5帧至少3帧双人”门最终保留 0 个（逐例为 0/2/0
  帧命中）。因此管线按合同在 SAM2 前停止，输出 anonymous atom=0；不因零覆盖降低门槛。
  该 test11 结果证明 fail-closed 生效，但未提供真合框人工 Gold，不能解释为 recall=0 或成功率。
- [x] 对 test11 冻结规则选出的全部 5 事件发起独立飞书盲审，只显示黄色目标区域，不显示
  单帧/五帧门结果；标签仍为真多球员/单人假候选/裁判场外/看不清。该轮只判断 0 输出是
  正确拒绝还是漏掉真合框，不回调 `3/5` 阈值，不将同一 test11 再当后续 unseen 考场。
  owner 结果为 5/5 单人/假候选：最终五帧门正确拒绝 5、false accept=0，并排除单帧门的
  3 个 false accept。由于该批真多人正例为 0，recall 明确 unavailable；只能证明本负例
  scope 的拒绝有效，不能证明对未来真合框不会漏检。
- [x] 将 test11 的重叠换轨改按“遮挡事件节点”建候选，不直接 union identity：复用冻结
  `IoA>=0.25`、事件邻域 `±3` 帧及同 shot 后续 `1..60` 帧起轨合同，从 2240 条 observation /
  34 条 raw track 中物化 146 个拥挤帧、20 个 dormant node、110 条真实候选边和 20 条
  `no_assignment`。现有 immediate motion 只用于盲审排序，20 个节点均保持 pending；首轮
  review package 为每个 A 遮挡前端点并列展示 B/C/D top-3 后续候选，以及 none/uncertain，
  不据 motion top-1 自动合并，也不再把 test11 称作 unseen。
- [x] 完成上述 20 个 test11 节点的 owner 多选复核：7 个节点确认存在后继同人边、7 个
  明确都不是、6 个 uncertain；共确认 8 条 same edge，其中 1 个节点同时选择 B+C，直接
  证明遮挡后可能产生同人重复轨而不能假设单一后继。motion top-1 覆盖 7/7 positive node，
  但也会在 7 个 definite-none node 上照常给出 top-1，因此它只能排序、不能自动 merge；
  下一步把 duplicate successor 作为等价候选组，并接 role/team/number/cannot-link 后再做
  one-to-one/拒识求解，6 个 uncertain 原样保持 pending。
- [x] 将此前验证过的 SAM2 visible-mask 思路接入这 20 个换轨节点做首轮 development
  诊断：source 从结束前 30 条、target 从开始后 30 条 observation 中，只选与其他 player
  symmetric IoA<0.15 的 clean seed；完整帧以 production bbox 提示 SAM2 base-plus，分别
  比较遮挡前后 mask 内 HSV histogram。20 个节点中 14 个有双侧 clean mask；其中 resolved
  6、definite-none 5、uncertain 3。mask 最相似候选命中 5/6 可用 positive；看过本轮标签后
  扫描出的 distance<=0.40 在该小 scope 保留 5/6 positive、误接纳 0/5 definite-none，优于
  “motion top1 无拒识”。但该阈值 label-seen 且 clean mask 缺失 6/20，只记录为下一独立视频
  的冻结候选；缺失或冲突继续 pending，不晋升 production。
- [x] 进一步实跑真正的 SAM2 base-plus 短窗双向视频传播：从 source 最后 clean seed 向
  后传播，并从每个 candidate 的首个 clean seed 反向传播，以双方 mask 对 endpoint bbox
  的 symmetric IoA 几何均值作为 bidir consistency。20 个节点中 14 个有双向证据；7 个
  owner-positive 中 5 个的正确 edge 可用，SAM2 在这 5/5 均把 owner-same 排第一；5 个
  definite-none 可用节点的最佳 bidir 均 `<=0.009`。label-seen 扫描中 `>=0.95` 保留 5/5
  可用 positive、0/5 none、0/3 uncertain，但这不是 unseen promotion threshold；另 2 个
  positive 的正确 edge 因 clean evidence 缺失而不可评价/自动连接。证明双向传播比独立
  mask 颜色更适合做强拒识候选，但仍须接 pose 单人门与 mask-guided ReID 后再冻结外测。
- [x] 在同一双向传播 endpoint mask 上加入完整帧 YOLO pose single-person containment：每套
  pose 至少4个 `conf>=0.25` 关键点，至少35%落入mask才计入。5个owner-same最佳边中4个
  双端各含恰好1套pose；另1个反向source mask含2套pose，被禁止写入clean identity memory。
  `bidir>=0.95 + pose-single` 仍为0个definite-none/uncertain接纳，但自动clean coverage从
  5降到4。该拒绝不表示identity边必错，只表示mask受多人污染；后续part ReID可继续为其
  排序，但在获得新的clean streak前不得更新identity memory。
- [x] 先以不训练的 mask-guided visible-part descriptor 做增量消融：在双向 endpoint mask
  内按归一化人体高度切 head/torso/lower 三段，只比较双方都有像素的part HSV histogram。
  可用范围仅6个节点（5 resolved、1 uncertain），5个positive均排对，但与bidir SAM2已经
  排对的5个完全重合；5个definite-none的传播mask均已塌缩为零，part evidence正确保持
  unavailable而不是负证据。故该轻量part descriptor在test11没有证明增量，不晋升；学习型
  KPR part embedding推迟到出现“多个非零bidir distractor”的新独立scope再做，避免为无判别
  样本增加复杂度。

- [x] 按 owner 提醒将 SAM2 双向传播扩大到 test3–9 既有 Gold：从307个遮挡事件中选择
  含至少一条 reviewed same/different 的17事件，并保留这些事件的全部79条候选边。17事件中
  15个有双向证据；5条 reviewed-same 仅3条双向可用，其中1条高分、2条塌缩为0；同时4条
  reviewed-different 的事件最佳边 `bidir>=0.95`。因此七场 Gold 推翻“test11 上可用阈值可直接
  泛化”的印象：SAM2闭环证明像素路径可回环，不证明身份相同。该证据降级为 soft path cue，
  禁止单独自动merge；下一步必须与appearance/team/role/number/cannot-link和no_assignment联合。
- [x] 对此前owner通过的3个双/多人SAM2连续片段专门做“交叉后是否交换匿名身份”一致性审计：
  分别比较首末帧每条visible mask的head/torso/lower HSV，穷举2×2或3×3全部一对一排列。
  3/3事件的原anonymous ID对角分配均为最低cost，正常解释相对次优交换解释margin为
  `0.503/0.307/0.142`，支持11/13/16帧内身份顺序未交换。该证据建立在同一批owner已接受
  propagation mask上，不是独立identity Gold，故仅记 `identity_preserved_supported`，不开放
  global identity inference。owner已目视复核3个首末编号对照并确认“没问题”；该轮记为
  `owner_single_review` development evidence，下一步需把逐帧首次歧义点加入边界测量。
- [x] 固化上述3段的逐帧首次歧义边界，而不是把SAM2能力写成固定“5–16帧”：test3安全段
  `373–383`（11帧）在384帧首次出现单mask命中多套pose且pose被两个mask复用；test4安全段
  `1293–1305`（13帧）在1306帧首次出现一个mask包含两套pose；test7安全段`30–45`
  （16帧）在46帧首次出现一个mask无pose。test3/test4在失败后虽有帧重新通过，但合同明确
  不跨首次失败点自动续接，边界外身份回到`uncertain`。checksum-bound产物记录3/3边界及
  原始`pose_hits`，继续`advisory_only=true`、`identity_inference_allowed=false`，未改模型或阈值。
- [x] owner目视复核推翻了“首次pose失败=SAM2首次歧义”的解释：先看384/1306/46帧均未见
  串人，再把三段从原目标帧重新向后传播到+20并逐帧展示新增10帧；owner确认“完全没有串人”。
  现有development可见连续范围至少为test3 `373–399`（27帧）、test4 `1293–1323`
  （31帧）、test7 `30–60`（31帧）。因此上一项产物只保留为pose gate触发记录，不再作为
  SAM2 identity boundary；合同修正为pose一对一失败仅标`pose_evidence_unavailable`并触发
  review，不得单独截断传播或宣告身份交换。真正停止仍需mask消失、合并、明显串人或其他
  独立证据；本轮仍是`owner_single_review` development evidence，不是pixel/identity Gold。
- [x] 将owner确认未串人的27/31/31帧SAM2结果实际接入现有遮挡sidecar全链路，而非只留
  可视化：3事件/89帧/209个visible-instance mask经`materialize_crowded_instance_advisory`
  转为209条identity-unknown实例，再由`build_crowded_anonymous_track_atoms`形成7条连续匿名
  atom，最后与既有front/back图合成统一crowded-scene advisory（4对遮挡关系、3条有向
  depth edge）。相对上一版40帧/93 observations增加到89帧/209 observations；独立重跑
  payload逐字节一致，遮挡链路定向8测试与全量632测试均通过。该次证明现有流程能消费
  扩展SAM2遮挡结果，但新事件自动触发与无需owner逐段确认的production gate仍未完成。
- [x] 增加有界的SAM2遮挡自动触发请求层：输入checksum-bound候选，只对至少3帧重复多人
  证据的事件生成`10帧向前+20帧向后`任务，每场最多5个；请求固定执行完整帧visible-person
  独立seed和multi-object propagation，且`identity_status=unknown`、禁止identity assignment。
  Pose合同明确为advisory，单独失败不得终止SAM2。用冻结且不含owner答案的10个box-inflation
  候选实跑，6场10/10均形成请求，其中包含已验证成功的test3/test4/test7三事件；本步只完成
  自动触发/调度合同，批量GPU executor及自动输出质量拒绝门仍是下一步，不能把“已发请求”
  冒充10个事件均恢复成功。
- [x] 按owner要求将效果验收改成连续视频，并补跑此前未进入长段验收的test6/test8：均以
  目标帧SAM2独立visible mask为seed，双向传播覆盖`-10..+20`共31帧，视频固定显示完整画面、
  不同颜色mask、P1/P2/P3和原始帧号。owner逐段目视确认两段均“完全没问题”，即本轮未见
  漏人、罩错人或编号交换。连同此前test3/test4/test7，当前共有5个owner-reviewed多人事件
  在27–31帧范围保持可见匿名身份稳定；仍是single-review development evidence，不冒充
  pixel/identity Gold，其余自动触发请求也不得据此自动判成功。
- [x] 执行剩余5个冻结触发请求：4个得到至少2个clean seed并生成31帧视频，test3:f127仅
  1个clean seed，按合同保持`unavailable`而不伪造第二人。首轮test4:f1004的P2/P3实际是
  同一人重复seed，owner视频验收发现后用mask IoU=0.905、较小mask containment≈1.0复核；
  新增visible-mask seed去重门（IoU>=0.80或containment>=0.95），自动拒绝P3并以P1/P2重跑。
  owner确认修正版及其余3段均“没问题，稳的一批，都没问题”。本轮最终4/4可审视频稳定、
  1 unavailable、0强猜；原三seed视频明确superseded，不计成功。
- [x] 将此前远端临时命令收敛为正式批量GPU executor：消费checksum-bound SAM2 requests
  与视频绑定，自动抽取有界窗口、Pose提出完整帧人体框、SAM2生成seed、visible-mask去重、
  双向multi-object propagation，并逐事件输出匿名mask archive和owner review MP4。少于2个
  去重后seed固定输出`unavailable`；可运行结果固定`pending_owner_video_review`，在owner确认前
  不进入identity assignment。由此遮挡路径已从“自动触发请求”接到“自动跑GPU并出审核视频”，
  不再依赖一次性手写远端脚本。
- [x] 直接接入原appearance采集口径做bbox vs SAM2 visible-mask A/B，而非继续只看分割视频：
  在3个owner已通过事件、209条遮挡观察上，用相同HSV描述子比较visible bbox全像素与精确
  person mask。bbox内平均57.77%像素不属于该人的visible mask；mask采样令同帧不同人距离
  `0.4182→0.5476`（+30.94%），但同一atom相邻帧距离也`0.1259→0.1448`（稳定性-15.03%）。
  综合的“不同人分离/时序噪声”比值`3.322→3.782`（+13.83%）。结论是mask对遮挡下区分
  不同人有净收益，但不能逐帧直接覆盖identity memory；应做多帧聚合并仅在mask质量可用时
  更新，下一步接真实复位候选排名A/B，wrong merge仍须保持0。
- [x] 落地风险窗口在线 guard、SAM2 跨身份批处理、tracker-box reseed 与双向所有权 resolver；
  14 个信号合并为 4 个 GPU batch，机器对 expected raw tracker 的 conflict accept 降为 0/210。
  owner 视频复核发现 F172 身份错位、P07/P10 瞬切、远端漏框及 P08 篮筐/广告牌假 seed，证明
  raw-track consistency 不等于 physical identity。该候选明确 owner rejected，不晋升 production；
  根因与下一步窗口级 one-to-one+hysteresis+human gate 写入 2026-08-14 research 和 handoff §0.6。
- [x] 落地窗口级 `window_joint_anonymous_ownership_solver`：human/player seed 门先排除
  hoop/board/advertisement；全体身份同一帧 Hungarian 一对一；cannot-link 与外观冲突冻结
  memory；单帧优势不能换主；无证据则 dormant，禁止为凑满 10 人强配。机器 invariant 与
  tracker-consistency / physical-owner review 分列；`require_complete_window_decisions`
  拒绝 F170 后缺素材的审核视频。仍为 advisory，不接 production，不宣称真人零错。
- [x] 用 F90–F177 **完整同范围** production tracklets（不是截断的 SAM archive）接入
  solver 并物化 `outputs/test9-window-joint-ownership-video-v1/`：88/88 帧、每帧 9 个
  身份决策、P08 未进池、collision/forced/non-player/memory-conflict 均为 0。F171–F177
  每帧仍有 6 个 assigned 框，不再出现 F170 后整板消失。tracker-consistency 冲突 242
  只作诊断；`physical_owner_review=null`，等待 owner 看视频。旧 bidirectional video
  仍是 owner rejected。
- [ ] 将手工 LR 作为 soft edge，增加 best/second margin、team/role/number/overlap hard constraints 和可选 court-space continuity。
- [ ] 把窗口求解接到全局 identity graph：deterministic one-to-one/min-cost-flow，不逐轨贪心挂锚、不默认不可逆 union。
- [ ] 允许未命名但连续的 anonymous identity；与 named coverage 分开计量。
- [ ] 以全局重求解产生 assignment change 与 correction event/latency。
- [ ] 输出自动/人工/pending 分层及唯一内部 ID。
- [ ] 对 `without_court` / `with_court` 做同折消融；readiness 已能消费独立
  checksum-bound v46 court 包，下一步接 global graph，court 缺失不得变成负证据。
- [x] 完成 connector pair 级 court advisory 诊断：126 对 owner Gold 中 96 对位于
  test5–9，89 对两端有 usable court；固定 8m/s 物理可达性诊断不改变
  frozen visual+team 的任何连接，只阻断 structural rule 的 1 条 wrong merge。
  结论为当前 v46 court 对 connector 边际价值近零，继续 advisory，不升 hard constraint。
- [x] 按 owner 要求追加 development tuning：在 frozen visual+team baseline 上把 visual
  扩展门扫描到 round threshold `score<=-0.5`，再经 spatial hard-negative constraint
  graph 顺序合并，closure 从 6/26 提到 10/26、wrong merge 仍 0。加入 court
  `speed<=4m/s` 后结果完全相同，说明提升来自 visual 放宽+约束图，不来自 court。
  该阈值看过当前 Gold，仅冻结为下一 unseen 候选，不晋升 production。
- [x] 追查“court 为什么没生效”：原先仅用 endpoint speed 作 reject，信息被 visual
  baseline 完全覆盖；改为把 `log1p(clipped court speed)` + availability 放进严格
  7-fold LOO multi-cue LR 后，direct same 8→11、wrong merge 4→2，证明 court 有真实
  增量。但剩余 2 个 test6 wrong merge 均为 same-team 且 court 物理可达，spatial
  constraint graph 也无法阻断；因此 court 应作为 soft ranking feature，而非单独 hard gate。
- [x] 将上述 court soft feature 正式固化进 checksum-bound connector evaluator：config
  绑定 `court-connector-advisory-diagnostic-v1` manifest，逐折仅用 training-fold 可用
  court speed 中位数填补缺失并携带 availability；正式输出同时报告原 11 维 LOO、
  `+court soft` 与其 spatial constraint graph。实跑仍复现 direct 11/26、wrong merge=2；
  constraint graph 为 10/26、wrong merge=2。该方法有真实增量但未过零错并门，推荐生产
  基线保持 6/26、wrong merge=0，`production_change_allowed=false`。

## Phase 6 — Validation and promotion

- [ ] 7 场 leave-one-game-out 报告 wrong merge/split、unknown promotion、coverage、collision、convergence。
- [x] 完成 cross-track connector 子范围的 7 场 LOO wrong merge/split 与 closure/hard-constraint
  报告；该报告不冒充 observation/named identity/correction latency 的全管线验收。
- [x] splitter/connector 子基准中 94 clean 进入主分；7 questionable held 单列诊断，
  禁止进入拟合或主准确率分母；全管线其余分项仍待统一报告。
- [ ] 自动区 wrong merge=0、unknown/non-player promotion=0、collision=0。
- [ ] 输出 `wrong merge=0` 下的 coverage Pareto 曲线，并在完成开发基准后把冻结 promotion 点写回 PRD；50% 只作阶段目标。
- [ ] test11 无人工 lock smoke 达到 t17/t2/t18/t27 合同。
- [x] `.venv/bin/python -m pytest -q courtstate` 全绿（618 passed；8 个既有 PyTorch warning）；
  新 GTA splitter 与 multi-cue 评估均连续 3 次输出 byte-for-byte 一致。
- [ ] 所有 manifest 明确 `test10_opened=false`。

## Phase 7 — Spec and handoff

- [ ] 更新 track-atoms、team、number-anchor 和 tracks I/O 自动化合同。
- [x] 更新 `SESSION_HANDOFF.md` 为 2026-08-07 当前唯一权威交接；旧版原样备份到
  `SESSION_HANDOFF_HISTORY_2026-08-06.md`。新交接面向能力较弱/便宜模型，已写明自动覆盖、
  剩余人工比例、未过门项、工作树基线、精确复现命令、SHA256、失败恢复、场景矩阵、
  test10 封存门与可直接复制的后继启动提示词。
- [ ] 提交前按 Trellis check / update-spec / batched commit 流程执行。
- [ ] test10 首考前再次取得用户批准。
