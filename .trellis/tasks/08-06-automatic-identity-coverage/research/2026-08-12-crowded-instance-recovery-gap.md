# 拥挤多人实例恢复缺口（2026-08-12 owner 发现）

## 已确认事实

- 当前主检测权重不是普通行人模型。bb198 的
  `weights/rfdetr_basketball/README.md` 说明它由 `Roboflow/rf-detr-nano` 在篮球广播
  数据集上微调，类别为 `ball/player/referee`；模型 SHA256 为
  `c141ac1f05ffce2ac678406df34143efb03d3470f32a6817505de3fdb8b76c35`。
- 该训练集主要来自 Celtics 比赛，模型卡明确提示数据多样性不足；player AP=0.6228，
  总 mAP=0.4681。因此“篮球专用”不等于已经覆盖 CBA 高重叠贴防场景。
- 第二批 label-unseen owner 盲审 44/44 已完成：6 same / 12 different / 26 uncertain。
  owner 明确观察到部分证据中一个大框同时罩住多人。
- 冻结门在 18 个确定关系上的 label-unseen 结果：KPR top1+`score>=0.76`+team reject
  为 same 6/6、different reject 12/12、wrong merge=0；margin+motion 门及两门交集均为
  same 4/6、different reject 12/12、wrong merge=0。26 uncertain 不计分；merged-box 原因
  尚未分层，因此结果只确认小 scope 安全性，不授权 production。
- 当前已有 overlap IOA / SAM-mask quality gate、`multi_person` 拒绝、appearance memory
  freeze 和 clean-sample selection；这些只能避免混合特征污染，不能把单个 merged box
  恢复成两个实例。
- `pose_split_sam2.py` 当前仍是“每个 detector box 提示一次 SAM2”，不是单框内多人
  instance splitter；没有 front/back occlusion graph，也没有 visible/amodal/unknown 区域合同。

## 后续调试清单（先诊断，后决定是否训练）

1. 保存并对比 NMS 前候选、NMS 后检测和最终 track 输入，把失败拆成：
   `detector_single_merged`、`nms_suppressed_second`、`dual_box_contaminated`、
   `fully_occluded`。
2. 对第二批 26 个 uncertain 回溯并增加质量原因；merged detection 不进入普通 ReID
   阈值计分，避免把实例输入错误归因给 KPR。
3. 在约 10 个代表性 ROI 上做局部高分辨率 RF-DETR 复检与多人 pose 第二意见；全局
   阈值/NMS 不先改。
4. 若得到两套可靠人体关键点，分别用本人的正点、另一人的负点和上一帧 mask 提示
   SAM2，输出两个 `visible_mask`；无法归属的像素保持 unknown。
5. 建立 `front/back/unknown` 遮挡图。完全不可见者保持 dormant/predicted，冻结 appearance
   memory，不伪造可见框；分离后再做二对二身份复位。
6. 只有诊断证明主要失败是 detector recall/localization，且 NMS/局部复检无法解决时，才
   训练或微调 detector。训练数据必须增加 CBA 域的贴防、卡位、挡拆、多人纠缠 hard
   examples，并逐人保留独立框/可见 mask/遮挡关系；使用 game-disjoint 验证，重点报告
   crowded-person recall、merged-box rate 和漏人率，不只报告总体 mAP。

## 2026-08-12 首轮 label-informed 诊断（provisional）

- 仅对 26 个 owner `uncertain` 的 122 张既有证据 sample 做局部 ROI pose 第二意见；这是
  label-informed failure analysis，不是 held-out 指标，也没有改变生产检测/跟踪。
- 使用本地 `yolov8m-pose.pt`（SHA256
  `dbe539ea268db2534390942cfdf206e521f376f19e5415967a57f6a2ddfa3c90`），把原框横向扩展
  0.5 倍、上方 0.2 倍、下方 0.15 倍，在 bb198 以 `/home/d0ng/venv/bin/python`、
  `conf=0.08/imgsz=512` 推理；只统计至少 4 个置信度 `>=0.25` 关键点且中心落入原框的实例。
- 13/26 个 uncertain event 在至少 2 张证据图中出现 `>=2` 个 pose instance 中心；另有
  10/26 只出现 1 张 multi-pose 信号，3/26 没有 multi-pose 信号。该结果证明“clean IOA
  因没有第二 detector box 而漏过多人污染”是值得正式审计的强信号，但 pose 也可能把原框
  附近的相邻人体计入，尚不能直接等价为 merged-box Gold。
- 尝试在同一 114 个完整帧上回放 RF-DETR `conf=0.05` 的 NMS 前候选时安全停止：规定的
  bb198 runtime `/home/d0ng/venv/bin/python` 当前缺少 `transformers`，报
  `ModuleNotFoundError: No module named 'transformers'`。没有改环境、没有改用被禁止的其他
  Python。下一步需先取得依赖安装许可或提供由合法 runtime 生成的 raw detection cache，
  才能诚实拆分 detector 原始漏人和 NMS 误删。

### 依赖批准后的 RF-DETR 回放

- owner 随后批准继续；在规定 runtime 中安装模型卡对应的 `transformers==5.10.2` 后，
  成功对 114 个完整帧回放篮球 RF-DETR `conf=0.05` 原始候选。当前等价的
  `conf>=0.30 + player NMS IoU=0.70` 下，122 个 sample 中 111 个原框内只有 1 个 player
  center，11 个有 `>=2`；降到 `conf=0.05` 后分别为 88 和 34。NMS 在 6 个 sample 中把
  原框内 2 个 `conf>=0.30` center 压到 1 个，但这些高 IoU 候选可能只是同一人的重复框，
  不能据此宣称 NMS 错删真人。
- 与 pose 信号按 event 做保守的重复证据分层：4/26 在当前全帧检测已有重复双人候选，
  9/26 仅在低阈值全帧检测重复恢复第二候选，7/26 是 pose 重复多人而 RF-DETR 仍单人，
  6/26 没有重复多人信号。说明失败不是单一 NMS 原因。
- 局部放大 ROI 在原 `conf=0.30` 上使 19/26 event 重复输出多个 player 候选，低阈值再增
  6 个；但逐图检查发现大量篮架广告、身体碎片、场边工作人员和邻近人物假框。结论是
  **局部放大能提高 recall，但单独使用会严重损害 precision**，不能直接回灌 tracker，
  也不能把“候选数增加”冒充成功拆人。下一步必须做 RF box + 独立 pose skeleton +
  时序前后轨迹三方一致性，只把稳定的多实例提案送入 SAM2；其余保持 pending。
- 已新增 checksum-bound `evaluate_crowded_instance_recovery_diagnostic.py`：先对局部 RF player
  box 做 IoU=0.70 NMS，再与至少 4 个可见关键点的 pose box 按 IoU>=0.25 一对一匹配，最后
  要求同一 left/right 证据侧至少 2 帧均有 `>=2` 个匹配实例。正式输出为 16/26
  `repeated_rf_pose_multi_instance`、10/26 `insufficient_repeated_multi_instance_evidence`。
  该门只减少单模型假阳性，不能排除 RF 与 pose 对篮架/身体碎片的相关误检；因此全部
  `automatic_split_allowed=false`、`identity_decision=pending`，下一步仍需原轨时序运动/
  人体完整性约束和 owner quality Gold 后才能试 SAM2 双实例。
- evaluator 已继续绑定 occlusion candidate manifest 及逐场 production tracklets，并为左右
  证据轨分别计算 observation count 与中心轨迹跨度（按中位 bbox height 归一化）。要求多人
  重复证据所在侧至少 3 个 observation、span>=0.2 后，11/26 进入
  `high_priority_temporal_multi_instance`，5/26 仅保留 RF+pose 重复证据，10/26 仍证据不足。
  轨迹运动能排除部分静止篮架/广告碎片，但运动的场边人员或跟随主体的错误大框仍可能通过，
  所以这 11 个只适合作为下一步 SAM2/owner quality 小样本，不是 automatic splitter 输入。
- 11 个 high-priority case 已在 bb198 用 SAM2 base-plus 跑双实例可见 mask：每个实例消费
  匹配 RF box，并用另一 pose box 中心作负点。11/11 非空，10/11 的两 mask 相对较小 mask
  overlap<0.25；`occ-862de84b0bc0d485` overlap=0.981，明确未分开。逐图检查同时证明低
  overlap 也会把邻近独立人员、篮架/广告碎片分成两个 mask，因此数值分离成功不能冒充
  “原合框内两个真人”成功。冻结 artifact 为
  `outputs/occlusion-sam2-dual-instance-diagnostic-v1/`，11 个 case 全部
  `owner_quality_label=pending` / `automatic_split_allowed=false`。
- owner 完成 11/11 质量复核：4 `true_two_player_split`、6 `false_second_instance`、1
  `uncertain`。owner 同时确认 SAM2 对给定目标的 mask 通常准确，主要失败来自扩大 ROI 后
  选到场外人员/框外目标，以及初始 detector bbox 没有完整覆盖人物。因此后续重点是 full-frame
  proposal/bbox repair，不是继续调 SAM2 mask 阈值。
- bb198 RTX 3060 Ti 上完成事件旁路速度基准（11 个 owner-selected case）：warm per-case
  局部 pose 53.34ms、局部 RF-DETR 28.75ms、SAM2 base-plus image encode 136.99ms、两个
  mask 14.55ms，合计 233.63ms/event；完整原帧 SAM2 encode 为 142.63ms，说明切回完整帧
  在该样本上没有显著额外代价。模型加载合计约 2.12s，常驻进程可摊销。该数字不含主检测/
  tracker GPU 竞争和视频解码，且 selection 看过 owner label，不能冒充整场 FPS；若极端把
  307 个 dormant event 全部触发旁路，纯 warm inference 粗上界约 72s/场。
- 对 4 个 owner 确认真双球员案例改为完整原帧 SAM2，并以 visible mask 外接框作为修复框。
  owner 4/4 复核结果为仅 1 个 `both_player_boxes_complete`，3 个
  `one_or_both_boxes_incomplete`，没有框错人。说明完整帧能消除 ROI 边界截断，却不能恢复
  被另一人遮住而当前没有像素的肢体；SAM2 visible mask 准确与 full-person bbox 完整是两个
  不同合同。artifact 为 `outputs/occlusion-fullframe-sam2-bbox-repair-owner-quality-v1/`，
  `automatic_bbox_repair_allowed=false`。后续若需要 tracker 的完整框，应输出单列
  `visible_bbox` 与 `amodal_bbox_advisory`：后者只能由遮挡前完整框、pose 尺度/骨架和运动预测
  联合估计，低置信时沿用 predicted/unknown，不得伪装成当前帧直接观测。
- owner 进一步指出上述 mask 仍被 box prompt“框死”；复核代码确认该质疑成立：完整帧虽被
  编码，但 SAM2 仍消费旧 RF box，随后显示的矩形又是 mask 外接框，所以“颜色都在框内”
  本身没有证明 mask 能越过旧框恢复完整人物。
- 已重跑严格 point-only 对照：旧框只用于从完整帧 YOLO pose 结果中关联两套骨架，SAM2
  实际调用 `box=None`；每人用自身所有 conf>=0.25 关键点作正点、另一人关键点作负点。
  4/4 失败，SAM score 分别约 `[0.0001,0.039]`、`[0.00005,0.00034]`、
  `[0.00024,0.00096]`、`[0.00002,0.00002]`，mask 退化为大片球场或单像素。结论是全帧
  拥挤场景下 pose point-only 的空间约束不足；不能据此生成 bbox，更不能送 owner 重审。
  下一条正确路线是从遮挡前已确认 clean visible mask 做 SAM2 video propagation，并以历史
  bbox/pose 构造宽松 advisory amodal region；若没有 clean prior，保持 pending。
- 首轮 30 帧左右的自由视频传播虽保留两个彩色 mask，但 owner 复核指出大量串人。追查后
  确认根因之一是初始化按当前 pose/RF 邻近匹配，未绑定原 production tracklet；传播时间
  过长后 SAM2 只维持视觉连续区域，不能保证身份连续。
- 已做固定轨迹的 13 帧短窗对照：以同一 production tracklet ID 在目标前/后 5 帧的框为
  seed，只传播到目标拥挤帧。4 个真双人视觉案例中，1 个在 source tracklets 中两个 proposal
  都只对应 track 33，判 `unavailable_collapsed_to_one_source_track`，不伪造第二轨；1 个仅有
  遮挡后双轨 observation，因此只反向传播；另 2 个可双向传播，forward/reverse 对同一实例
  的目标 mask IoU 为 `[0.980198,0.730687]` 和 `[0.972989,0.983656]`，目标双 mask 互相重叠率
  均为 0。视觉上较长传播明显稳定，但仍是看过 owner 标签的开发诊断，且 tracklet 本身可能
  已在更早处串人；只能作为“短窗+固定轨+双向一致性”有价值的依据，不能证明自动拆人准确率。
- owner 复核发现双向一致性较弱案例的紫色 mask 实际同时罩住两个人，揭示 mask-to-mask
  overlap 与 forward/reverse agreement 都无法检查“一个 mask 内多人”。补充完整帧 pose
  containment 后，该例正向/反向的 `pose_instances_per_mask` 均为 `[1,2]`，准确命中 owner
  观察；另外两例为 `[1,1]`。当前判定采用每套骨架至少 4 个 conf>=0.25 关键点、其中至少
  35% 落入 mask 的开发口径。由此将 `single_person_mask_gate_passes=false` 作为硬拒绝，
  但 true 不能反推成功：pose 漏检仍可能把多人 mask 误报为单人，必须与 RF proposal、
  双向一致性及 owner Gold 联合验证。
- 进一步对 seed→target 的每一传播帧运行同一 containment，并要求两个 mask 各恰好命中
  一套且 pose index 不重复。失败例正向 unsafe source frames 为
  `[775,776,777,780]`，反向为 `[779,780,781,782,783,784,785]`；另外两例各自全部路径
  无 unsafe frame。失败从 seed 邻域即出现，说明 source track bbox 本身已罩多人，SAM2
  只是忠实传播了污染 prompt。工程含义是 clean-seed gate 必须前置于 SAM2；若 seed 不是
  单人一对一，不能启动传播，更不能期待后处理自动拆成两个身份。
- 对 collapsed 单轨案例 `test3:shot1:track33:f351` 做检测端回溯：production 只有 bbox
  `[674,297,740,463]`；完整帧 YOLO pose 在邻域经 IoU 0.55 骨架 NMS 后给出 3 个候选。
  其中 `[748.7,219.3,793.7,348.9]` 与 RF-DETR 高置信 referee box IoU 0.848，按 role
  冲突拒绝；另两套 pose box 分别为 `[670.5,320.1,751.8,473.2]`（13 kp）和
  `[663.8,298.9,725.5,444.9]`（17 kp），均由 player detections 支持。说明该例可从
  `merged production box -> two advisory player proposals` 恢复候选数量，但 proposal
  高重叠、box 仍可能不完整；需要跨帧一对一稳定和 owner Gold 后才能考虑 tracker split。
- 展示已改为左右对照：左图只保留黄色 production 单框，右图只显示绿/紫两个 proposal，
  因而不存在“三个人”的语义。以 frame 351 两个 player proposal 为种子做邻帧最小代价
  一对一关联时，349–357 可形成两条短候选链；但回溯至 348，第二链跳到此前已由 RF
  role 判为 referee 的骨架。由此确认 proposal 数量恢复只是第一步：时序链还必须带
  player/referee role consistency，冲突即截断并保持 pending，不能只凭中心距离延长。
- 已加入逐帧 RF role evidence：对每套 pose box 比较 player/referee 的最大
  `IoU * detector_score`，player 必须达到 0.10 且严格强于 referee。frame 348 的两套 pose
  因此变成 1 player + 1 referee/conflict，双链在此停止；frame 349–357 均至少有 2 个
  player-consistent proposal。以 351 为 seed 的一对一时序关联在该区间最大总 cost 0.357、
  最小 best/second margin 0.269，没有为了延长轨迹吞入裁判。注意 frame 350/357 仍分别有
  3/4 个 player proposal，表示候选集合包含邻人或重复骨架；一对一 margin 可做歧义拒绝，
  但当前单例不足以冻结阈值，输出继续 advisory/pending。
- 横向复用同一未调参规则到另外 3 个真双人案例：每例取 target±6 共 13 帧，均能双向
  关联完整窗口而不触发 player/referee 冲突或 margin<0.08；最大 total association cost
  分别为 0.399、0.730、0.328，最小 best/second margin 分别为 0.472、0.109、0.732。
  这支持 role-gated short chain 具有跨案例可复用性。不过每帧 role-consistent player
  proposal 数仍达 3–9，且可视化中存在只覆盖头肩/半身的 pose bbox；“没有串角色”不能
  等价为“框完整”。下一门应独立检查 bbox completeness/amodal extent，不用扩大时序窗口。
- 针对第一例末帧紫色局部框，visible bbox 高仅 71px，而该轨历史框高约 137px。单纯保持
  顶边并拉到历史身高会产生 `[528.8,246.5,609.1,383.5]`，明显把站立尺度错误施加到
  当前屈曲/起跳姿态，并扩大邻人污染风险。骨架本身双髋 conf 0.924/0.933、双膝
  0.558/0.600，但双踝仅 0.203/0.229；沿每侧 `hip→knee` 向量外推 0.9 倍得到缺失脚踝，
  联合全部 conf>=0.25 关键点与肩宽 padding 后，姿态感知 bbox 为
  `[530.1,257.1,610.5,355.2]`。结论：历史身高只能作尺度 sanity check，不能决定扩框方向；
  姿态外推也仍是 `amodal_bbox_advisory`，没有 owner/amodal Gold 不得回写 detector bbox。
- 把姿态补全检查扩展至另外 3 例的完整 13 帧短链（78 person-frame）：只有上述紫色局部框
  触发 `hips>=0.5 + knees>=0.5 + ankles<0.25` 外推，其余 77 个已有足够可见范围或不满足
  可靠外推条件。对拟议 amodal bbox 再做其他完整帧 pose containment 后，唯一扩框候选
  包含另一套骨架至少 4 个且 >=35% 的可见关键点，故判 contaminated；安全有效候选为
  0/78。结论是 pose-direction 能减少盲目扩张，但不能解决贴身遮挡下的实例归属，当前
  `automatic_bbox_repair_allowed=false` 必须保持，框完整度仍需检测器/专门 amodal 监督。
- 已生成 `outputs/occlusion-detector-training-annotation-pack-v1/` 作为数据路线的 seed：4 个
  owner-confirmed 事件、19 张稀疏抽帧、理论最少 38 个独立人物实例。每张要求分别标注
  visible bbox 与 visible mask，裁判保持独立类别，记录 front-to-back occlusion order（看不清
  允许 unknown）和 clip-local anonymous ID；明确不要求人工猜不可见肢体的 amodal bbox。
  同一事件全部帧必须在同一 split。该 scope 过小、强 label-informed 且高度时序相关，manifest
  固定 training/evaluation/production 均不允许；下一步应先扩充独立 CBA 拥挤事件并按 game/
  event disjoint 划分，再讨论 detector fine-tune，不能用这 19 张得出效果结论。
- 已把 scope 扩成 `outputs/occlusion-detector-event-pool-v1/`：26 个独立事件各 1 张完整帧，
  覆盖 test3/test4/test5/test6/test7/test8=`8/3/3/6/1/5`，mining class 为 high-priority 11、
  repeated 5、insufficient 10。既有质量 provenance 是 4 true split、6 false second、1 uncertain、
  15 unreviewed；这些标签只供 audit，盲标时不得展示。事件标签先分
  `true_multi_player / single_or_false / referee_or_staff / uncertain`，真多人再标逐实例 visible
  bbox+mask。所有 hard negative 原样保留；同 event 不跨 split，正式评估还必须 game-disjoint。
  当前仍只有 26 个事件且未完成实例标注，manifest 固定 training/evaluation=false。
- 15 个无既有 quality label 的事件已生成
  `outputs/occlusion-detector-event-triage-review-v1/` 飞书盲审包，binding SHA256 为
  `c6cc3c68896fe469f8b4b3a8b6c88557800ce830612dcb0cb87d7856b3199bc6`。公开题面仅显示
  黄色 target region 与四类事件按钮；private manifest 才保留 game/sample/mining provenance。
  Hermes deterministic handler 已切换到该包并重启，开始卡已发送。该轮仅做事件分流，
  不产生实例框、训练资格或 detector 指标。
- owner 已完成 15/15，提交 binding 匹配、无 missing/extra，结果严格为：
  `referee_or_staff_interference=5`、`single_or_false_proposal=5`、`uncertain=5`、
  `true_multi_player=0`。与 owner 总结“基本都是看不清、篮筐或裁判”一致。结果冻结在
  `outputs/occlusion-detector-event-triage-owner-audit-v1/`；5 个 uncertain 不允许折算为
  hard negative，10 个明确非多人可用于未来 proposal false-positive/role rejection 诊断，
  但本轮没有新增任何可做双人实例精标的正事件，training/evaluation 继续关闭。
- 26 题完整标签按原 mining class 回算：high-priority=`4 true/6 false/1 uncertain`（4/11），
  repeated=`0/5/0`，insufficient=`0/5/5`；全部 true 均集中在 high-priority。未来默认只审
  high-priority，可直接避免 15/26 个本轮无正例题，但这是 development scope 的队列优先级，
  不是 recall 证明。进一步把逐帧 Pose proposal 与完整帧 RF player/referee 的
  `IoU*score` role gate 应用于 11 个 high-priority：4 true 全保留，2 false 被排除，仍剩
  4 false+1 uncertain，confirmed yield 从 4/11 到 4/9。说明 role gate 有一定省审价值但
  无法解决邻近球员/重复骨架；禁止在该 11 题上继续扫阈值并报告泛化精度。
- 为避免继续复用低命中 occlusion-reacquisition miner，新增独立 development selection：同一
  production track bbox 相对该轨中位框 `width>=1.45x`、`area>=1.55x`、`w/h>=0.48`，
  排除既有26事件±20帧，每轨连续候选按5帧聚类、每场最多5个。test3–8 得27个事件帧；
  完整帧 Pose×RF role 初筛18个。加入“每套骨架至少4点且>=35%可见点落入 production box”
  和5帧中至少3帧双人后剩13项，再对同场±10帧跨轨去重为10个新事件。该规则全在 owner
  看新题前固定，未用旧标签调阈值。审核包
  `outputs/occlusion-box-inflation-owner-review-v1/` binding 为
  `f054f5c3e632e683b23a17e429a981660126cc37fd68bfa3a29dc9b059140c6b`，飞书开始卡已发送；
  仍只做盲审分流，不自动拆轨或开放训练。

## 安全边界

- 本方向目前 `advisory_only=true`、`production_change_allowed=false`。
- merged/multi-person/fully-occluded 证据不得更新 ReID memory；证据不足保持 pending。
- court 仅作软证据；不碰密封数据，`test10_opened=false`。
