# 遮挡后身份复位：最小可验证方案（2026-08-12）

## 目标与边界

目标不是预测被完全遮挡球员的精确位置，而是降低两类代价最高的错误：

1. 遮挡期间把邻人外观写入原 identity memory；
2. 重新出现时贪心接错同队球员，随后错误不可撤销。

首版仅做离线、checksum-bound、advisory 评估，不改变 tracker 默认行为，不训练新模型，
不读取 test10。所有无法确认的复位保留 `pending` / `no_assignment`。

## 可复用的现有能力

- `run_tracker_on_detections.py` 已有 same-class overlap contamination 检测与 appearance
  update guard；污染 crop 可跳过 embedding 更新，新建于污染帧的 track 会保持
  `_appearance_untrusted=true`，直到第一条 clean observation 才初始化外观。
- 同文件已能独立开关 OccluBoost GTA recovery 与 second pass，可作为固定输入 A/B。
- `reid_quality_gate.py` 已有 bbox/SAM-mask overlap、mask fill、connected components、
  `heavy_occlusion` / `partial_occlusion` / `clean` 分类。
- `analyze_overlap_track_churn.py` 已能定位 crowd-associated track start/end、短轨与
  normalized jump，但明确只是 fragmentation proxy，不是身份真值。
- connector Gold 已有 26 same / 100 different 和 716 spatial hard negatives，可用于
  检查复位候选是否造成跨轨 wrong merge；global candidate universe 仍不完整。

因此首版不重复发明“遮挡期冻结 memory”，而是先把现有 guard 变成可审计状态证据，
再验证 delayed reacquisition 是否优于 greedy edge。

## 外部技术启发

### SAM2Long（ICCV 2025）

训练外维护固定宽度 memory tree，遮挡/重现时保留多条 segmentation pathway，按视频级
累计分数选择，而不是逐帧贪心把一次错 mask 写进 memory。映射到本项目：每次复位必须
至少包含 `candidate_1`、`candidate_2` 和 `no_assignment` 三种路径。

### Cutie（CVPR 2024）

使用 object-level memory query 与 foreground/background masked attention，避免 distractor
的像素匹配噪声。映射：identity memory 只能由 subject-safe clean observation 更新；遮挡
部位 unavailable，不能用整框邻人像素补齐。

### LOMM（ICCV 2025）

显式维护对象 presence/latest state，并分开处理 new object 与 existing object reappearance。
映射：新 atom 必须同时允许 `reacquired_existing`、`new_anonymous`、`non_player`、
`pending`，不得默认最近消失者复位。

### Bayesian/RFS MOT（2024）

把 birth/death/occlusion/re-identification/data association 放在统一递推中。首版不实现
完整 Bayes/RFS，只采用可复算状态机和 top-K hypothesis；后续 evidence 到达后允许重求解。

### Semantic SLAM loop closure

错误 loop closure 会污染整张图，因此局部视觉相似只能生成候选，必须经过语义、几何和
全图一致性验证。映射：复位边必须检查 team/role/number、court uncertainty、同帧互斥和
component cannot-link，不能只看 appearance。

## 首版状态机

```text
active_clean
  -> occlusion_suspected
  -> dormant
  -> reacquiring
  -> reacquired_confirmed | pending | new_anonymous

任一阶段发现外观突变且轨迹仍连续：identity_takeover_suspected
```

| 状态 | 更新 identity memory | 允许自动命名 | 输出 |
|---|---|---|---|
| active_clean | 是 | 证据过门时是 | visible |
| occlusion_suspected | 否 | 否 | visible/uncertain |
| dormant | 否 | 保留旧名但不输出可见框 | latent |
| reacquiring | 否 | 否 | candidate/pending |
| reacquired_confirmed | 通过 clean streak 后才是 | 是 | visible |
| identity_takeover_suspected | 否 | 否 | split/pending |

## 首版输入与输出

输入全部 checksum 绑定：

- frozen tracklets/detections；
- overlap or SAM subject-safety evidence；
- connector private candidate/Gold ledger；
- 可选 v46 court advisory；
- 固定参数配置。

输出：

- `occlusion_events.jsonl`：进入遮挡、结束、track end/start、证据来源；
- `reacquisition_candidates.jsonl`：每个 dormant event 的 top-K + no-assignment；
- `hypothesis_paths.jsonl`：累计窗口内的路径分数、availability、conflicts；
- `evaluation.json`：greedy/delayed/no-assignment A/B；
- `manifest.json`：输入输出 checksum、安全标志。

所有输出固定：

```text
advisory_only=true
production_change_allowed=false
training_allowed=false
test10_opened=false
```

## 评分与约束

### 候选生成（高召回，不作 identity 决策）

- 同 shot、时间顺序合理；
- dormant age 在配置范围；
- team/role 不是可靠冲突；
- court unavailable 不过滤；可靠 court 只排除明显物理不可能；
- appearance/number 可缺失，缺失保持 unavailable。

### 延迟累计

- 每个 candidate 收集 10/20/30 帧窗口的 clean observation；
- appearance 只读取 clean memory，不在 reacquiring 期更新；
- number/team/role/court 分别保留 availability 和不确定性；
- `no_assignment` 永远参与比较；
- best/second margin 未过门则 pending。

### component 级确认

- spatial same-frame hard negative；
- 可靠号码冲突；
- 可靠 team/role 冲突；
- 已确认 identity 同时可见；
- 加入后 component closure 是否引入 reviewed different。

## 评估门槛

必须同时报告：

- identity takeover / wrong merge；
- successful reacquisition / same connected；
- wrong split / no-assignment；
- confirmation latency median/p95；
- dirty memory update count；
- pending/manual ratio；
- 按 overlap、gap、team、court availability 分层。

首版 promotion 条件仍为 development Gold `wrong merge=0`；若 delayed 方法只靠增加
pending 达到零错，必须如实报告覆盖变化，不能称效果提升。当前 Gold 不能评价所有遮挡，
因此结果只叫 `development_reacquisition_candidate`。

## 实施顺序

1. 把现有 overlap guard 的污染/冻结/clean reinit 事件物化为审计输出；
2. 建 occlusion end -> track start 的完整候选全集，并强制加入 no-assignment；
3. 先用现有 deterministic evidence 做 greedy 与 top-K delayed replay；
4. 接 component-level hard constraints；
5. 再做 SAM mask/pose-part clean appearance 消融；
6. 只有现结构证明有效后，才考虑训练 orientation/part/number 模型。

## 首版候选物化结果

实现：`build_occlusion_reacquisition_candidates.py`，配置：
`occlusion_reacquisition_benchmark_config.json`，输出：
`outputs/occlusion-reacquisition-candidates-v1/`。

固定规则只使用 production tracklets 的 bbox/shot/frame：同类 player symmetric IOA
`>=0.25` 形成 crowded frame；track end 在其前后 3 帧且不等于 shot end 时形成 dormant
event；枚举同 shot 后续 1–60 帧内所有 track start，并强制加入 `no_assignment`。
Gold、team、court、appearance 分数都不参与候选选择。

| game | rows | tracklets | crowded frames | dormant events | candidates |
|---|---:|---:|---:|---:|---:|
| test3 | 4337 | 42 | 434 | 32 | 159 |
| test4 | 11528 | 178 | 1164 | 166 | 1424 |
| test5 | 2297 | 30 | 213 | 22 | 104 |
| test6 | 2159 | 35 | 211 | 25 | 154 |
| test7 | 2271 | 30 | 225 | 22 | 112 |
| test8 | 2463 | 28 | 273 | 24 | 108 |
| test9 | 2434 | 24 | 210 | 16 | 61 |
| **total** | **27489** | **367** | **2730** | **307** | **2122** |

其中恰有 307 个 `no_assignment`，每个 event 一个；所有候选均为 pending，
`identity_decisions_made=0`。test4 的候选量明显更大，后续 evaluator 必须单列 per-game
候选密度与 pending，不能让该场数量主导阈值。下一步在不改变该全集的前提下绑定 Gold
和 deterministic evidence，比较 greedy immediate 与 10/20/30 帧 delayed top-K。

## 首版 Gold 绑定与 motion replay

实现：`evaluate_occlusion_reacquisition_candidates.py`，输出：
`outputs/occlusion-reacquisition-evaluation-v6/`。Gold 绑定分两层：每个 raw track endpoint
取 source 侧最近的已分配 Gold observation、target 侧最早的已分配 Gold observation；跨
raw component 的 same/different 只接受 owner-single-review connector ledger，未覆盖 pair
保持 `unknown_or_outside`。

2122 个候选扣除 307 个 `no_assignment` 后，1815 个 track-start 候选中：

- reviewed same：5；
- reviewed different：29；
- unknown/outside：1781。

307 个 event 中只有 5 个包含 reviewed same candidate、14 个包含 reviewed different，
290 个没有任何可判 connector relation。该结果再次证明现 owner connector Gold 只覆盖
冻结 feature scope，不能诚实评价完整遮挡复位 universe。

motion score 使用 source 最后 5 个 observation 拟合图像坐标速度，对 target 前
1/10/20/30 个 observation 计算 body-height normalized extrapolation residual 中位数，并加
弱 box-height 变化惩罚。结果：

| ranking | top1 same | top1 reviewed different | top1 unknown | top2 contains same |
|---|---:|---:|---:|---:|
| immediate | 4/5 | 0 | 1 | 5/5 |
| delayed 10 | 4/5 | 0 | 1 | 5/5 |
| delayed 20 | 4/5 | 0 | 1 | 5/5 |
| delayed 30 | 4/5 | 0 | 1 | 5/5 |

因此：

1. 单靠延长 motion window 没有改善 top1，不能作为复位突破；
2. correct candidate 在 5/5 中都进入 top2，支持保留多假设而不是贪心提交；
3. top1 的一条 unknown 不能算错也不能算对；
4. `no_assignment` 在 307/307 event 均存在，当前自动身份决策固定为 0；
5. 下一步应在同一 top2/path 框架中增加 clean appearance、team/role/number，不能继续
   调 motion 阈值，也不能用 5 个 same event 校准 production gate。

### Team evidence 消融

绑定 test3/5/6/7/8/9 的既有逐 observation team evidence；每条 raw track 至少 3 个
known observation 且多数比例 `>=0.75` 才形成稳定 A/B，否则 unknown。关系分布：

| Gold relation | same team | opposite | unknown |
|---|---:|---:|---:|
| same（5） | 3 | 0 | 2 |
| different（29） | 9 | 14 | 6 |
| unknown/outside（1781） | 124 | 120 | 1537 |

Team opposite 能独立标出 14/29 个 reviewed different，且本范围未击中 reviewed same；
但把 opposite 候选排在 same/unknown 之后并没有改变 10/20/30 observation 的 top1/top2
结果，仍为 4/5 与 5/5。原因是当前 5 个 same event 的原 motion top candidates 已非
opposite；team 是有用 reject evidence，但不是当前 top1 瓶颈。并且该 team evidence 尚无
game-disjoint correctness calibration，继续作为 development soft/reject diagnostic。

### Frozen visual evidence 子范围

把 owner connector source manifest 中已有 `visual_different_score` 按 component pair 精确
绑定回遮挡候选。1815 个真实 track-start candidate 中只有 36 个具备该 frozen appearance，
因此只能做 available-subset ranking；缺失 appearance 不作为负证据，也不能排在已知候选
之后冒充全 universe 排名。

在仅有的 5 个含 reviewed same event 上，frozen visual available subset 达到：

- top1 same：5/5；
- top1 reviewed different：0；
- top2 contains same：5/5。

这比 motion 的 4/5 更好，明确指向“遮挡后视觉复位值得继续”；但 36/1815 的特征覆盖和
5 个 same event 远不足以称自动方案有效。下一步不是调 frozen visual threshold，而是为
完整 reacquisition universe 生成 subject-safe、遮挡冻结的 clean appearance，再做相同
ranking；若缺失率仍高则保持 no-assignment/pending。

### Clean appearance request 全集

新增 `build_occlusion_clean_appearance_requests.py`，只读取冻结 candidate package、production
tracklets 与 checksum-bound 原视频，不读取 Gold/identity label，也不提取 embedding。clean
定义为目标 player bbox 对同帧任一其他 player 的 symmetric IOA 均 `<0.15`；source memory
从最近 120 个 observation 取最多 5 个 clean sample，target confirmation 从最初 30 个
observation 取最多 5 个。遮挡 observation 直接跳过，绝不更新 memory。

正式输出 `outputs/occlusion-clean-appearance-requests-v2/`：

| game | real candidates | both sides ready | source missing | target missing |
|---|---:|---:|---:|---:|
| test3 | 127 | 87 | 22 | 21 |
| test4 | 1258 | 936 | 138 | 206 |
| test5 | 82 | 31 | 23 | 34 |
| test6 | 129 | 96 | 12 | 21 |
| test7 | 90 | 36 | 23 | 39 |
| test8 | 84 | 48 | 13 | 27 |
| test9 | 45 | 29 | 8 | 8 |
| **total** | **1815** | **1263** | — | — |

可请求覆盖为 69.6%，共 1512 个去重 clean sample。所有 request 仍为 pending，自动 identity
decision 为 0；缺失 clean source/target 不作为不同人证据。下一步是逐场物化 checksum-bound
frame/pose/KPR 特征并回灌同一 evaluator，而不是降低 clean gate 来追覆盖。

### Clean KPR 实跑

已在 bb198 使用 `/home/d0ng/venv/bin/python`、YOLOv8m-pose 与 frozen KPR 完成 1512 个
sample 的特征提取，并回传 checksum-bound pose/KPR manifest。正式 evaluator 输出：
`outputs/occlusion-clean-appearance-evaluation-v2/`。

| 指标 | 结果 |
|---|---:|
| 全部真实候选 | 1815 |
| KPR 可用候选 | 1263 |
| 含 reviewed same 且 KPR 可用的 event | 4 |
| top1 same | 4/4 |
| top1 reviewed different | 0 |
| top1 unknown/outside | 0 |
| top2 contains same | 4/4 |

首次运行曾得到 3/4，追查发现 test4 错绑了 6966 帧全场 `test4.mov`，而 production
tracklets 实际来自 1409 帧 `cba_test4_shot4.mp4`。两者虽同分辨率但 frame index 不同，
导致 pose missing=417/822、平均 quality=0.158。改用远端 production 同源视频（SHA256
`981109a4…`）后，pose missing 降至 21/822、平均 quality 升至 0.630，原失败 event 的
reviewed same 恢复 top1，最终为 4/4。

这证明“让已有方案真正有效”的关键之一确实是输入 lineage/时序严格同源，而不是继续调
算法。但 4 个 eligible event 仍远不足以校准 production gate；当前只能确认 clean KPR
ranking 方向有效，所有 identity decision 继续为 pending，下一步需扩充遮挡复位 Gold。

补充 pair-level 诊断（仅描述排序能力，不冒充准确率）：4 个 reviewed same 与 26 个
reviewed different 的 KPR similarity AUC=0.798；same 范围 0.613–0.833，different 范围
0.476–0.799，明显重叠。也就是说 event 内相对排序目前 4/4，但不存在可直接照搬的全局
similarity threshold。下一步 Gold 必须优先覆盖每个 event 的 top1/top2 unknown pair 与
小 margin 情形，随后按 game-disjoint 方式校准 no-assignment/pending gate。

### Owner 遮挡复位盲审包

已生成 `outputs/occlusion-reacquisition-owner-review-v1/index.html`，共 65 个 candidate-only
case：test3–8 各 10 个、test9 5 个。其中 37 个 top1 KPR similarity `>=0.7`，24 个
top1/top2 margin `<=0.1`。选择策略只决定人工队列优先级，不产生 label；公开 HTML 已核验
不含 `event_id`、raw track ID、KPR score 或既有 Gold relation。owner 导出结果后仍需经过
checksum/binding 校验，且 owner single review 只能作为 development Gold，不能冒充独立双审。

飞书交互卡片已完成 65/65：答案状态与 append-only event audit 分离，revision 1–65 连续，
全部来自同一 owner open_id，package binding 一致。标签为 same=25、different=20、uncertain=20。
`finalize_occlusion_owner_review.py` 已冻结输出
`outputs/occlusion-reacquisition-owner-development-gold-v1/`：仅 45 个确定关系进入 development
评估，20 uncertain 保留但不进入分母。人工判断只回答“是不是同一个人”；即使画面主体是
裁判，也不会由 identity relation 自动推导 role，`role_inference_allowed=false`。

### Development 零错确认门

`evaluate_occlusion_confirmation_gate.py` 将 owner development Gold 与完整 KPR、motion、team
证据 checksum-bound 连接。当前 Gold 上两条不同结构都找到零 wrong merge 点：

| development gate | correct same | missed same | correct reject | wrong merge |
|---|---:|---:|---:|---:|
| KPR top1 + score>=0.76 + opposite-team reject | 18 | 7 | 20 | 0 |
| KPR top1 + margin>=0.10 + motion<=1.0 | 18 | 7 | 20 | 0 |
| 两门交集 | 14 | 11 | 20 | 0 |

这说明保守自动复位已出现可用的 development 安全点，但不能宣称商用通过：规则是在当前
45 个确定关系上选择的，且样本选择本身偏向高相似/小 margin hard cases。正式状态仍是
`automatic_identity_decisions=0`、`production_change_allowed=false`；把两门及其交集冻结后，
必须在下一批 unseen owner/双审关系上比较，任何 wrong merge 都回退 pending。
