# Track atoms 实验规范

> 适用范围：`courtstate/experiments/hota_eval/track_atoms/`。本目录只做 raw track
> 内身份污染边界的诊断与排序；在 Gold-0 达到门槛前，不改变生产跟踪默认行为。

## 输出契约

- 输出必须明确标记 `advisory_only=true`；规则或模型只能提出候选，不能自动切轨、
  合并身份或写入 global ID。
- 每个候选必须携带 raw tracklet、边界前后帧、可复算特征、参数和输入 checksum。
- court-space 进入 connector 时必须单列 `without_court` / `with_court` 同折消融；只能在
  checksum-bound 且可用的 observation 上形成 soft feature。缺失、outside 或不可用 court
  不得作为负证据；填补统计只能来自当前 training fold，并携带 availability indicator。
- court 的物理可达只能否定明显瞬移，不能证明同一身份；未在 game-disjoint Gold 达到
  `wrong merge=0` 前必须保持 `advisory_only=true` / `production_change_allowed=false`。
- 人工 Gold ledger 存在冻结 artifact 目录，不提交真实比赛逐帧真值到 Git。
- 图片缺失、描述子不可用或证据冲突时必须安全降级；不得用默认身份填补未知值。
- SAM2遮挡触发请求必须保持有界计算量，并固定`identity_status=unknown`、
  `identity_assignment_allowed=false`。Pose只用于提出多人seed或标记证据不可用，单独的
  Pose漏检、复用或一对多命中不得终止SAM2传播、宣告身份交换或触发自动merge。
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
- whole-track 完整性普查必须纳入冻结窗口内全部至少有 2 个观察的 raw track，不得按
  detector、颜色、team 或 feature score 选题；单帧轨迹无法判断，必须保留 unknown。
- whole-track 公开页只能展示完整按时序排列的绿框观察和无时长的断帧提示，不得泄露
  raw track/frame ID、team、detector 输出、分数或旧标签。默认问题只有整段纯净、
  中途换人、看不清；`uncertain` 不得折算为纯净。
- whole-track 播放默认不得快于 1 帧/秒，必须提供暂停、上一帧、下一帧和时间轴拖动；
  更快速度只能由 reviewer 主动切换，不能用快速循环迫使人工凭瞬时印象判断。
- whole-track 单审只能建立 provisional impure 定位队列，不能直接成为 boundary Gold、
  计算 detector recall 或进入训练；impure 轨迹必须二分定位边界并做独立复核。
- impure 定位若按 owner whole-track 标签筛选，必须显式记录
  `label_informed_selection=true`、`held_out_evaluation=false`，不得把聚焦裁决成绩冒充
  held-out detector 指标。已有冻结 candidate 可先进入放大上下文裁决；无 candidate 的
  impure track 必须显式列为 unresolved，再进入粗到细定位，不能静默丢弃。
- 即使 impure 轨迹上的 candidate 被确认 different，也只证明定位到至少一个变化；必须
  按保护带切分并复验所有派生 atom 的整段纯度，排除同轨多次换人后，才能计算该 reviewed
  scope 的 boundary recall。
- localized atom builder 对 `different_identity` 和 `uncertain` 都必须切分；stable anchors
  之间的所有原始观察输出 `track_atom_id=null` / `unknown_transition`，不得分给左右 atom。
  派生 atom 必须使用新的匿名 atom key，保留 `source_tracklet_key` provenance，并在 purity
  复验通过前保持 `identity_eligible=false` / `training_allowed=false`。
- 派生 atom 的 whole-segment 复验若仍为 `impure_track`，必须进入无损的 purity-guided
  粗到细二分：只二分 impure parent，中点两侧观察全部保留，不得在尚未确认的中点擅自
  建保护带或丢帧；已确认 pure 的 parent 只按 provenance 保留，`uncertain` parent 继续
  保持 unknown。二分 child 仍是匿名、identity-ineligible 的待审片段，不能把二分本身
  解释成身份边界；短到无法保证每个 child 至少 2 个观察时必须显式输出 unresolved。
- impure child 短到无法继续无损二分时，终端定位必须穷举该 child 内全部相邻观察对，
  每对只问 `same_identity`、`different_identity` 或 `uncertain`。这种 label-informed
  人工定位事件必须标记 `boundary_pair=true` / `source_detector=exhaustive_adjacent`，不得
  冒充 `boundary_candidate` 或 detector 输出；pure child 不重复入队，uncertain child
  继续保持 unknown。穷举结果只能定位已观察变化，detector recall 仍必须为 `null`。
- 无损二分的 sibling child 之间仍有一个未审连接边界，不能因两侧 child 各自 pure 就
  默认相连；最终合成前必须逐一复核所有 cross-leaf join。若同一观察两侧的相邻对都为
  `uncertain` 且 owner 明确说明框归属不清，可把该观察登记为 ambiguous，并直接比较其
  前后稳定观察；这个 bridge 仍是 `boundary_pair`，不能把中间坏框分给任一身份。
- 审核问题必须区分“目标身份换人”和“框同时罩多人/前后归属不清”：只有目标明确从一人
  换到另一人才标 `impure_track` / `different_identity`，后者必须标 `uncertain`。owner
  的框归属原因可作为 append-only quality note，但只能绑定到同一 package/decisions
  checksum 下的 uncertain review ID，不得事后覆盖原始提交。

## 终端相邻对的 unresolved scope 合同

### 1. Scope / Trigger

- 多轮无损二分后，同一代既有已成功二分的 impure parent，也有短到无法继续切分的
  unresolved parent 时触发。
- 终端相邻对只允许消费 bisection manifest 明确列出的 unresolved ledger；不得把同一代
  已成功二分、已由 child 继续复核的 impure parent 重复入队。

### 2. Signatures

```text
build_impure_track_adjacent_review.py
  --tracklets PATH
  --source-manifest PATH
  --purity-audit PATH
  [--unresolved-bisection-manifest PATH]
  --output PATH
```

### 3. Contracts

- 未提供 `--unresolved-bisection-manifest` 时保留旧行为：穷举 purity audit 中全部 impure
  atom 的相邻观察对。
- 提供后，manifest 的 tracklets、source manifest、purity audit checksum 必须分别等于
  CLI 输入；同目录 `unresolved_impure_atoms.jsonl` 必须匹配 manifest outputs checksum。
- selection 固定输出 `terminal_unresolved_scope=true`，并在 inputs 中同时绑定 bisection
  manifest 与 unresolved ledger；`impure_track_keys` 只能是 ledger 中的 parent key。
- ledger 中每条 parent 必须仍是 audit 的 `impure_track`，观察数、首帧、末帧和
  `too_short_for_lossless_bisection` 原因必须与输入 observation 精确一致。
- manifest 的 bisected parents 与 unresolved parents 必须互斥，且并集完整覆盖 audit 中
  全部 impure atom；`dropped_observations` 必须为 0。

### 4. Validation & Error Matrix

- manifest 允许 identity/training 或不是 advisory-only -> 拒绝。
- 任一 CLI 输入 checksum 与 manifest inputs 不同 -> 拒绝。
- unresolved ledger 缺失、checksum 被修改或 count 与 summary 不同 -> 拒绝。
- unresolved key 重复、不在 tracklets、不是 impure 或观察 metadata 不符 -> 拒绝。
- bisected/unresolved 重叠、两者没有完整覆盖 audit impure scope、summary 计数不符 -> 拒绝。
- unresolved scope 为空 -> 拒绝，不生成空审核包。

### 5. Good / Base / Bad Cases

- Good：5 条 impure 中 4 条已二分、1 条 3 观察 unresolved -> 只为该 1 条生成 2 个相邻对。
- Base：一个 audit 的全部 impure 都是 terminal short -> unresolved scope 覆盖全部，正常出题。
- Base：调用方没有 bisection manifest -> 兼容旧的“全部 impure”终端流程。
- Bad：看到上一代 audit 有 5 条 impure，就把其中 4 条已拆 parent 再次出相邻题。

### 6. Tests Required

- 合成两个 impure parent（一个 bisected、一个 unresolved），断言只选择 unresolved 的
  `N-1` 对，且 selection 绑定两个新增 checksum。
- 篡改 ledger、删除 bisected parent coverage、伪造 observation count 均须失败关闭。
- 未传新参数的既有路径继续穷举全部 impure，并保持重复构建逐字节一致。

### 7. Wrong vs Correct

```text
Wrong:  audit impure=[A,B], bisection parents=[A], unresolved=[B] -> 再审 A 和 B
Correct: checksum 验证完整 scope 后，只穷举 B；A 继续沿 child lineage 处理
```

## Lineage follow-up 与审核绑定合同

### 1. Scope / Trigger

- 无损二分产生多个最终 leaf，需要关闭 leaf 之间尚未复核的连接边界时，运行 lineage
  follow-up；相邻复核共享同一个 uncertain 观察时，可额外生成跨该观察的 bridge。
- 审核 HTML 的提示、按钮语义或交互发生变化时，必须重新生成 package binding。
- owner 对 uncertain 结果补充“框不唯一贴人”等原因时，只能追加 quality note。

### 2. Signatures

```text
build_track_atom_lineage_followup.py
  --root-tracklets PATH
  --root-manifest PATH
  --bisection-manifest PATH  # 按父子顺序重复传入
  --adjacent-audit PATH      # 按证据生成顺序重复传入一份或多份
  --output PATH

evaluate_impure_track_boundary_review.py
  --review-package PATH
  --decisions PATH
  --output PATH
  [--quality-notes PATH]
```

### 3. Contracts

- lineage selection 固定输出 `review_mode=track_atom_lineage_boundary_followup`、
  `boundary_pair=true`、`source_detector=human_followup`，且不得出现
  `boundary_candidate=true`。
- cross-leaf 事件使用 `localization_reason=unreviewed_sibling_partition_boundary`；
  bridge 使用 `bridge_over_owner_marked_ambiguous_observation`，并携带
  `ambiguous_frame_indices` 与 `source_review_ids`。
- lineage selection 必须 checksum 绑定每一份 `--adjacent-audit`。所有 audit 都必须是
  advisory-only、provisional single review、禁止训练的 exhaustive-adjacent 定位结果；
  review ID 与相邻边界对在全部 audit 范围内唯一，所有 case 必须引用最终 lineage leaf。
- uncertain edge 先跨全部输入 audit 汇总再按 leaf 和 anchor 排序，因此同一 leaf 上分散在
  不同终端轮次、但共享中间观察的连续 uncertain edge 仍能生成一个 stable-endpoint bridge。
- review manifest 的 `inputs.review_template.sha256` 必须参与 `binding_sha256`；页面
  localStorage namespace 必须由该 binding 隔离。
- quality notes 是 schema-v1 JSON object，顶层绑定 `source_binding_sha256` 与
  `submitted_decisions_sha256`；每条 note 只能引用同一提交内 label 为 `uncertain` 的
  `review_id`，并包含非空 `reason_codes` 和 `comment_zh`。

### 4. Validation & Error Matrix

- root tracklets checksum 不在 root manifest outputs 中 -> 拒绝构建。
- bisection parent 不是当前 leaf、child 不为两个或观察数不守恒 -> 拒绝构建。
- 任一 adjacent audit 模式、安全标志、summary 数量、label、source detector 或 anchor
  非法 -> 拒绝构建。
- 任一 adjacent case 引用的 atom 不是最终 leaf，或跨 audit 的 review ID / 边界对重复 ->
  拒绝构建。
- lineage boundary pair 重复 -> 拒绝构建。
- package binding、decisions checksum 或 uncertain label 与 quality note 不一致 ->
  拒绝导入，不降级为无绑定备注。
- reason code 不在白名单、review ID 重复或 comment 为空 -> 拒绝导入。

### 5. Good / Base / Bad Cases

- Good：两个 sibling leaf 各自 pure，但连接边界未审，生成一题 cross-leaf pair。
- Good：A-B 与 B-C 都 uncertain 且 B 的框归属不清，登记 B 为 ambiguous，生成 A-C
  bridge；B 仍不分给任一身份。
- Good：A-B 与 B-C 来自两份不同终端 audit，但属于同一最终 leaf 且共享 B，仍生成 A-C
  bridge，并在 inputs 中分别绑定两份 audit checksum。
- Base：只有一条 isolated uncertain edge，不生成 bridge，继续保持 unknown。
- Base：多份 audit 都只有 same/different，没有 uncertain；仍全部绑定，bridge 数为 0。
- Bad：把人工 follow-up 写成 detector candidate，或因左右 leaf pure 就默认连接。
- Bad：模板文案已改变但 binding 不变，导致浏览器载入旧 localStorage 答案。

### 6. Tests Required

- 合成 lineage 覆盖嵌套二分、全部 sibling joins、两份 audit 共享 uncertain 中心的 bridge、
  零丢观察和重复构建字节一致；断言事件中没有 `boundary_candidate`。
- 跨 audit 重复 review ID 或重复相邻边界对必须失败关闭；任一 case 不是最终 leaf 也必须拒绝。
- review builder 断言 template SHA 出现在 manifest、影响 binding，且新页面包含归属不清
  的提示语。
- quality-note importer 断言只有 uncertain decision 可绑定，并覆盖 binding/checksum、
  reason code、重复 review ID 和空 comment 的 fail-closed 分支。
- audit 断言人工事件只报告 boundary-pair 计数，`detector_boundary_recall` 保持 null。

### 7. Wrong vs Correct

```text
Wrong:  只传最后一份终端 audit，遗漏此前已复核边界；或左右 leaf pure 就自动合并
Correct: 有序绑定全部终端 audit，复核每个 child join；归属不清的观察继续保留 unknown
```

## 谱系证据到保守身份组件的重放合同

### 1. Scope / Trigger

- 全部 final leaf 已有 whole-segment purity，terminal impure leaf 已有穷举相邻对，所有
  cross-leaf join 已完成复核后触发。
- 该步骤只关闭当前 Gold-0 窗口的人工证据图，不产生生产 global ID，也不把单审结果直接
  开放给训练。

### 2. Signatures

```text
replay_track_atom_lineage_components.py
  --selection PATH
  --lineage-audit PATH
  --output DIR
```

### 3. Contracts

- selection 必须 checksum 绑定 root tracklets、root manifest、全部有序 bisection manifests
  和全部 terminal adjacent audits；后续 bisection manifest 必须形成 source-manifest 链，并
  各自 checksum 绑定上一代 purity audit。
- 每个 final leaf 必须恰好有一个 `pure_track`、`impure_track` 或 `uncertain` 结论；root 的
  全部观察必须恰好落入一个 final leaf，不能重叠或丢失。
- `pure_track` leaf 内部可形成 provisional component；`uncertain` leaf 的全部观察保持
  `unknown_transition`。terminal `impure_track` 只有在穷举相邻对完整覆盖 N-1 且至少有一条
  `different_identity`、没有 uncertain 时，才按 same/different 精确拆成 provisional component；
  否则整 leaf 保持 unknown。
- lineage audit 必须通过 result manifest、package private manifest、归档 decisions 和
  selection checksum 链。只对两端均已进入安全组件的 `same_identity` join 做 union；
  `different_identity` / `uncertain` 一律断开，触及 unknown leaf 的 same 也不得传播。
- 输出 `component_tracklets.jsonl` 与 `identity_components.json`；所有行继续固定
  `identity_eligible=false`、`training_allowed=false`、`provisional_single_review=true`，
  不写 `global_person_id`。summary 必须证明 `assigned + unknown = total`、dropped 为 0，
  并固定 `additional_manual_review_scheduled=false` 关闭同窗口重复逼审。

### 4. Validation & Error Matrix

- 任一 selection/manifest/audit/package/private/decisions checksum 断链 -> 拒绝重放。
- bisection source 顺序错误、final leaf 缺 purity、purity summary 与 tracks 不一致 -> 拒绝。
- final leaf observation count 不符、观察重叠或没有覆盖全部 root observation -> 拒绝。
- terminal impure leaf 没有精确 N-1 相邻覆盖，或 adjacent audit 额外引用非 impure leaf -> 拒绝。
- lineage audit case 与 private source event、decision label、review ID 或 summary 不一致 -> 拒绝。
- same union 后与不同人/不确定边形成传递冲突，或 component 跨越 root scope -> 拒绝。

### 5. Good / Base / Bad Cases

- Good：两个 pure leaf 的 join 为 same -> 合成一个 component，仍禁止训练和生产使用。
- Good：3 观察 impure leaf 的 adjacent 为 `[different, same]` -> 拆成 1 观察与 2 观察两个
  component，零丢观察。
- Base：pure leaf 之间 join 为 different/uncertain -> 两个 component 保持断开，观察本身不丢。
- Base：join 为 same，但一侧 whole leaf 为 uncertain -> same 不应用，不确定 leaf 全部 unknown。
- Bad：把 22 个 same 直接全量 union，跨过 5 个 whole-segment uncertain leaf。
- Bad：把 provisional component 当 global ID 或训练样本，掩盖单审与 unknown 风险。

### 6. Tests Required

- 覆盖 pure+same 的确定性合并和独立重复构建逐字节一致。
- 覆盖 same 触及 uncertain leaf 时不传播，断言 unknown 行活动 atom key 为 null。
- 覆盖 terminal impure 的 exact adjacent different/same 拆分，断言 N 观察守恒。
- 篡改任一 bound purity audit 必须失败关闭；生产真实 artifact 需独立双跑整目录一致。

### 7. Wrong vs Correct

```text
Wrong:  多数 join=left/right same -> 无条件把全部 leaf 连成身份，并开放训练
Correct: 只 union 两端都安全的 same；different/uncertain/非纯 leaf 断开，不可观测观察留 unknown
```

## 组件时序 KPR 与跨比赛泛化审计合同

### 1. Scope / Trigger

- 保守 lineage replay 已产生 provisional component，且需要判断通用 KPR 的精确单帧端点
  能否跨比赛安全区分 same/different 时触发。若最终 identity atom 已经裁决，评估输入必须
  先按 atom 收紧，不能继续使用可能跨 atom 的 raw-track 多帧池。
- 这是开发诊断，不把单审 component 当 Gold，不以一场局部完全分离推导生产阈值。

### 2. Signatures

```text
build_boundary_endpoint_audit.py
  --competition CBA --detector-audit PATH --gap-predictions PATH
  --continuous-predictions PATH --tracklets PATH --frames-dir DIR --output DIR

build_component_temporal_kpr_audit.py
  --competition CBA --component-result DIR --frames-dir DIR --output DIR
  [--samples-per-side 8] [--max-frame-span 24]

materialize_endpoint_video_frames.py
  --video PATH --samples PATH --dataset-output DIR
  --output-samples PATH --manifest PATH
  [--jpeg-quality 95] [--cpu-threads 2]

extract_boundary_endpoint_pose.py
  --dataset DIR --samples PATH --tracks PATH --output PATH --manifest PATH
  --model PATH [--device 0] [--cpu-threads 2]

evaluate_component_temporal_kpr.py
  --samples PATH --private-cases PATH --embeddings PATH --output PATH

evaluate_boundary_anchor_kpr.py
  --samples PATH --private-cases PATH --embeddings PATH --output PATH

compare_generic_kpr_crossgame.py
  --window2-report PATH --cba3-report PATH --output PATH
```

### 3. Contracts

- builder 必须验证 component manifest/report/tracklets checksum、观察守恒和安全标志；
  全部 lineage/terminal review 关系都写入私有 ledger，但只有 same/different 且两端都在
  安全 component 的关系可进入 provisional metric。
- 两个 v2 链路 builder（`build_boundary_endpoint_audit.py` 与
  `build_component_temporal_kpr_audit.py`）都必须显式传入 `--competition`
  （choices 只有 `CBA`，必填），非 CBA 失败关闭，并把 `competition` 写进 package
  manifest 顶层；两个 evaluator 在打开私有 ledger 前必须校验输入 package manifest
  （与 `samples.jsonl` 同目录的 `manifest.json`）显式 `competition=CBA`，字段缺失或
  非 CBA 一律失败关闭，同时在 evaluation 输出顶层写回 `competition` 并把 package
  manifest 的 path+sha256 绑进 `inputs.package_manifest`。已冻结的历史 v2 产物不重建，
  本要求只约束未来构建。
- `samples.jsonl` 与 `pose_tracks.jsonl` 不得含 label、eligibility、exclusion reason 或
  component ID；component membership、review label 和 source review ID 只留本机
  `private_cases.jsonl`。`uncertain` 和触及 unknown 的边必须排除，不得按特征分数改标签。
- 每侧最多取 anchor 附近冻结数量的同 component 观察；component 已证明 identity-pure 时
  可并列报告单帧和质量加权多帧。raw-track boundary context 在 final atom 裁决后必须只用
  精确 endpoint anchor 评估；未经 atom scope 验证的多帧池不得与 component pool 比较。
- 若远端复用原视频生成 JPEG，必须用单独 materialization manifest 绑定视频、原公开
  samples、解码参数、派生帧 SHA 和 rebound samples SHA；不得假装不同平台 JPEG 是本地
  冻结文件的逐字节副本。
- pose/KPR 都必须通过 `nvidia-smi` 和最小 CUDA tensor Gate，禁止 CPU fallback；CPU
  threads 只能为 1–3。旧可信 checkpoint 仅在先核对 SHA 后允许进程级
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`。
- provisional component 结果无论是否完全分离，都固定 `threshold=null`、训练/生产关闭；
  跨比赛比较必须使用相同的 `exact_single_anchor_endpoint` 口径，把各场 case 合并，并执行
  “一个数据集阈值迁移到另一个数据集”的诊断。
  只要合并分布重叠、迁移漏掉 confirmed different 或误切 same，通用 KPR 只能作为
  weak evidence。

### 4. Validation & Error Matrix

- component 输出 checksum、summary、frame coverage 或安全标志不符 -> 拒绝构建。
- same edge 两端落在不同安全 component，或 different edge 落在同一 component -> 拒绝，
  说明证据图或 artifact 被污染。
- 公开 sample/embedding 出现私有字段，sample/pose-track binding 不一致 -> 拒绝 GPU 输入。
- 视频帧无法 seek/decode、同帧 samples 的来源不一致、派生帧写入失败 -> 停止并不写可用
  materialization manifest。
- CUDA 不可用、样本/pose/embedding 覆盖不完整、prompt 缺失 -> 失败关闭，不降级 CPU。
- Window 2 报告缺少 `anchor_only=true` 或 `pooling_contamination_excluded=true`，或跨比赛
  输入混用 single-anchor 与 temporal-pool distance -> 拒绝比较。
- 报告 case count 与 summary 不符，或训练/生产安全标志被打开 -> 拒绝跨比赛比较。
- builder 未显式 `--competition CBA` -> 拒绝构建；输入 package manifest 缺失、没有
  显式 `competition` 字段或值非 `CBA` -> evaluator 拒绝评估，不产出 evaluation。

### 5. Good / Base / Bad Cases

- Good：32 条 reviewed relation 中 21 条安全 same/different 入评，6 uncertain + 5 unknown
  edge 显式排除；187/187 embedding 回传后本机才读取私有答案。
- Good：CBA3 局部分离但 Window 2 精确 anchor 仍重叠；合并分布和阈值迁移出现 same FP，
  因此冻结 standalone
  generic KPR，只把它保留为后续篮球时序模型的一路弱证据。
- Base：identity-pure component 的多帧 AUC 与单帧相同或更差 -> 如实报告，不把“使用了
  时序池化”等同于有增益。
- Bad：把同侧跨 final atom 的 raw-track observations 先池化，再把得到的低距离当 hard
  different 或训练依据。
- Bad：把 component ID 放进 GPU sample，或把单审 component 开放为训练身份标签。

### 6. Tests Required

- builder 覆盖 safe same/different、unknown endpoint、uncertain、terminal edge、公开字段
  leak scan、checksum tamper 和双构建逐字节一致。
- pose/materialization 覆盖 sample-track binding、私有字段拒绝、CLI 参数转发和派生帧
  binding；CUDA runner 的 coverage 与 CPU fallback 规则沿用 endpoint KPR tests。
- evaluator 覆盖单帧/多帧并列、quality weighting、missing embedding、prompt Gate、
  component leak 和 CLI 入口；exact-anchor evaluator 还要覆盖“混合 pool 不影响 anchor”、
  gap 精确端点、continuous split 两侧最近端点和 endpoint 缺失失败。
- cross-game comparer 覆盖“单场分离但另一场重叠”、阈值迁移 FP/FN、unsafe flags、混合
  feature 口径拒绝、summary count mismatch 和重复报告逐字节一致。

### 7. Wrong vs Correct

```text
Wrong:  把跨 identity atom 的 Window 2 raw-track context 池化后，与 CBA3 pure component 池直接比较
Correct: 两场都只比较精确 endpoint anchor；即使 different 零漏检，出现 2 个 same FP 仍保持 threshold=null
```

## 篮球时序身份基准种子合同

### 1. Scope / Trigger

- generic KPR 已被跨比赛审计降级为 weak evidence，需要把多场端点/component 上下文转换为
  篮球专用时序 encoder 可消费的确定性数据合同，但现有答案尚未达到训练 Gold 时触发。
- 首版只建立 `benchmark_seed`，不启动训练、不产生伪标签，也不把 boundary context 冒充
  identity-pure component。

### 2. Signatures

```text
build_temporal_identity_benchmark.py --config PATH --output DIR
```

config 顶层必须显式给出 `schema_version=1`、`competition=CBA` 与非空 `sources`；非 CBA
输入在读取 source 前失败关闭。每个 source 必须显式给出 `game_id`、`split`、源 package
与 KPR evaluation；同一 `game_id` 只能出现一次。boundary-context source 若未显式声明
已经验证 sequence purity，还必须提供 `sequence_scope.report` 与 `sequence_scope.rows` 的
final identity-atom 账本。

### 3. Contracts

- 公开 `samples.jsonl` 只含 checksum-bound frame/bbox/score，公开 `sequences.jsonl` 只含
  game/split/sample IDs；label、case/review ID、pair membership、hard-negative 标志只写
  `private_pairs.jsonl` 或 `private_exclusions.jsonl`。
- 当前 V1 seed 每侧要求 4–8 个按时间排序的观察，左侧保留最靠近边界的末 8 帧，右侧保留
  最靠近边界的前 8 帧。目标 attention encoder 仍是每侧 8–16 帧；未补足前不得宣称 V4
  数据就绪。
- uncertain、非 metric-eligible、任一侧少于 4 帧的 case 不得进入 pair；不改标签，必须在
  私有 exclusion ledger 记录原因和原始帧数。
- 每侧 sequence 的全部 sample 必须属于同一个 final identity atom，且 relation 必须与
  anchor 两端 atom 关系一致。跨 atom 的上下文写入 `sequence_crosses_identity_atom_boundary`
  exclusion；不得只因 exact anchor 可评就把混合 sequence 开放训练。
- confirmed different 的 generic KPR distance 落入同场 same 分布时标为 hard negative；
  若它被长度门槛挡住，必须计入 `hard_negative_candidates_before_length_gate`，不得让最终
  hard-negative 数量为 0 掩盖数据缺口。
- 源 manifest/evaluation 必须保持 training/production false 并完整绑定 samples/private
  cases checksum。当前非 Gold source 只能进入 `development_audit`，整个 seed 固定
  `gold_eligible=false`、`training_allowed=false`。
- split 以比赛为最小单位；禁止同一比赛或相邻帧跨 train/tune/test。未来开放训练前还要
  另建独立双审 Gold 与冻结 test，不能复用已经看过指标的 development audit 当 test。

### 4. Validation & Error Matrix

- source output/evaluation checksum 不符、sample ID 重复、case 引用未知 sample -> 拒绝。
- sequence-scope report 非安全、row 数量/checksum 不符、出现 active gid/identity eligible、
  observation key 重复或缺失 -> 拒绝。
- eligible case 缺少唯一 evaluation row 或 KPR distance -> 拒绝，不静默写 null。
- 公开 ledger 出现 label/eligibility/component/pair/review 字段 -> 拒绝。
- 同一 game 重复、非 Gold source 请求 train/tune/test、任一安全标志打开 -> 拒绝。
- 顶层 competition 缺失或不是精确的 `CBA` -> 拒绝，禁止把其他联赛素材混入 seed。
- 输出目录已存在 -> 拒绝覆盖，保证旧 benchmark 可追溯。

### 5. Good / Base / Bad Cases

- Good：两场 42 条 metric-eligible relation 先排除 3 条跨 identity atom 的 Window 2
  sequence，再经长度门槛形成 19 pairs；20 条 short 与 1 条不可用 hard-negative candidate
  都显式留在私有 exclusion ledger。
- Base：可用 pair 类别不平衡或 hard-negative=0 -> 只说明 adapter 可运行，不启动 GPU 训练。
- Bad：把每侧 3 帧 padding 成 4 帧、复制同一帧凑长度，或把 provisional component 开放训练。
- Bad：按 pair 随机切 split，导致同一比赛相邻画面同时进入训练和测试。

### 6. Tests Required

- 覆盖两场确定性构建、公开字段隔离、hard-negative overlap、uncertain/短序列 exclusion、
  跨 atom sequence 排除、scope checksum/安全标志失败、duplicate-game、checksum tamper、
  非 CBA config 失败关闭、CLI 和独立双构建逐字节一致。

### 7. Wrong vs Correct

```text
Wrong:  exact anchor 标签有效 -> 将同侧 raw-track context 全部视为同一人并立即训练
Correct: 先用 final atom scope 拦截混合 sequence；没有 identity-pure hard negative 就不训练
```

## CBA 同时组件时序难负样本合同

### 1. Scope / Trigger

- 保守 lineage replay 已得到 CBA provisional component，但既有时序 seed 没有足够的同队
  identity-pure hard negative，需要在不追加人工题的前提下建立开发审计时触发。
- 本合同只利用“同一帧不可能是同一人”的硬约束产生异人对；component 仍为单审结果，
  所以输出不能直接训练，也不能产生生产距离阈值。

### 2. Signatures

```text
build_simultaneous_component_benchmark.py
  --competition CBA --game-id ID --component-result DIR --frames-dir DIR
  --output DIR [--max-samples 8] [--max-frame-distance 24]
  [--max-simultaneous-iou 0.10]

evaluate_simultaneous_component_benchmark.py
  --benchmark DIR --materialized-samples PATH --materialization-manifest PATH
  --poses PATH --pose-manifest PATH --embeddings PATH --kpr-manifest PATH
  --output PATH
```

### 3. Contracts

- builder 固定要求 `competition=CBA`。same pair 只能取同一 reviewed component 的互不重叠
  时间半段；different pair 必须来自同帧出现、稳定 observed team 相同、component 不同且
  box IoU 不超过冻结阈值的两人。
- 每侧必须有 4–8 个真实观察，不复制或 padding 帧；同时异人上下文只取 anchor 前后冻结
  帧距内的同 component 观察。35 个 unknown 观察继续排除，不因缺样本强行归属。
- 公开 `samples.jsonl`、`pose_tracks.jsonl`、`sequences.jsonl` 不得含 component、pair、label
  或 hard-negative 字段；答案和 component membership 只留本地 `private_pairs.jsonl`。
- 新匿名样本使用每 sample 唯一的数值 `source_tracklet_id` 供 pose 对账，不公开可分组的
  `tracklet_key`。KPR runner 必须兼容该合同，输出仍只保留匿名 handle；不得为兼容旧脚本
  把 component key 上传 GPU。
- 远端从 CBA 原视频重新物化 JPEG 时，materialization manifest 必须绑定原公开 samples、
  原视频、rebound samples 和全部帧 SHA；pose/KPR manifest 再依次绑定 rebound samples、
  pose tracks、pose 输出和 embedding 输出。GPU Gate 失败时禁止 CPU fallback。
- evaluator 在打开私有 pair 前必须验证上述完整 checksum 链、样本/姿态/embedding 覆盖和
  匿名字段隔离。无论分布是否分离，单审审计都固定 `proposed_threshold=null`、Gold/训练/
  生产关闭；只能决定通用 KPR 是否仍值得作为 weak evidence。

### 4. Validation & Error Matrix

- 非 CBA、component 结果 checksum 或观察守恒不符 -> 拒绝构建。
- 同队状态不稳定、同帧 box 重叠超过阈值、任一侧少于 4 帧 -> 不生成 different pair；
  若一个 hard negative 都没有则整个构建失败，不用弱标签凑数。
- 公开账本含 component/label/pair 字段，或匿名 pose handle 在同帧冲突 -> 拒绝 GPU 输入。
- materialization 改变 bbox/frame/game/匿名 handle，或任一 pose/KPR checksum、coverage、
  CPU fallback flag 不符 -> 拒绝评估。
- pair 的 same 两端不是同 component，或 different 两端是同 component/没有同时出现证据 ->
  拒绝，不按 embedding 分数修改私有标签。
- embedding 覆盖不完整、prompt 缺失或泄漏私有字段 -> 失败关闭，不输出半套指标。

### 5. Good / Base / Bad Cases

- Good：15 个 CBA component 中 9 个可形成 disjoint same pair，另有 15 对同队 component
  在同帧空间分离；237 个匿名 sample、48 个 sequence 全部 GPU 可评，35 unknown 保持排除。
- Base：通用 KPR AUC 高于随机但 same/different 分布重叠 -> 如实报告混淆数、threshold null，
  将这些 pair 保留为以后篮球时序 encoder 的冻结开发基准，而不是当前训练集。
- Bad：把“同队且外观相似”直接当异人，却没有同帧互斥硬约束。
- Bad：为了让旧 KPR runner 跑通，把 component ID 写回公开 tracklet key，造成身份分组泄漏。

### 6. Tests Required

- builder 覆盖 same halves、同帧同队空间分离 hard negative、重叠 box 排除、component
  checksum tamper、非 CBA Gate、公开字段 leak scan 和匿名 pose handle 唯一性。
- KPR runner 覆盖没有 `tracklet_key` 的匿名 sample，断言输出保留数值 handle 且不添加
  component/grouping key；既有 raw-track sample 兼容路径继续通过。
- evaluator 覆盖完整 checksum 链、provisional 完全分离仍 threshold null、embedding tamper、
  非 CBA、私有字段泄漏和重复运行逐字节一致。

### 7. Wrong vs Correct

```text
Wrong: 同队外观相似 -> 自动标 different 并立即训练；或上传 component ID 让 GPU runner 分组
Correct: 只用同帧互斥 + 空间分离生成私有难负对；匿名 GPU 提特征，本地对账且 threshold=null
```

## 整体污染与相邻同人冲突的失败关闭合同

### 1. Scope / Trigger

- whole-track 慢速复核仍为 `impure_track`，且该段 N 个观察已经有完整 N-1 相邻对复核，
  但全部相邻对均为 `same_identity` 时触发。
- 这表示现有观察粒度无法给出可信的单一切点，可能是渐进漂移、连续框串扰或目标归属
  缓慢变化；不得继续机械二分直到人为制造一个边界。

### 2. Signatures

```text
resolve_impure_track_review_conflicts.py
  --tracklets PATH
  --purity-audit PATH
  --adjacent-audit PATH
  --output PATH
```

### 3. Contracts

- purity audit 必须是 `provisional_single_review=true`、`training_allowed=false`，并通过其
  review package manifest checksum 绑定输入 tracklets。
- adjacent audit 必须使用 `impure_track_adjacent_boundary_localization`，每个事件来自
  `source_detector=exhaustive_adjacent`，并精确覆盖该段有序观察的 N-1 对。
- whole impure + 全部 adjacent same 输出
  `status=unresolved_distributed_identity_drift` 和
  `reason=whole_impure_all_adjacent_pairs_same`。
- 原观察一行不少地写入 unresolved 输出，但活动 `track_atom_id` / `tracklet_key` 必须为
  null，`identity_assignment_status=unknown_transition`、`identity_eligible=false`、
  `training_allowed=false`；detector recall 继续为 null。

### 4. Validation & Error Matrix

- 任一 audit 不是 provisional 或允许训练 -> 拒绝构建。
- audit 绑定的 review package checksum 无效或 tracklets checksum 不同 -> 拒绝构建。
- purity track 不存在、观察数不符、review ID 重复 -> 拒绝构建。
- adjacent case 不是 exhaustive adjacent、label 非法、anchor 逆序 -> 拒绝构建。
- 实际相邻对不等于按输入观察顺序推导的完整 N-1 对 -> 拒绝构建，不把缺失项当 same。

### 5. Good / Base / Bad Cases

- Good：5 个观察 whole impure，4 个相邻对全 same -> 5 个观察全部保留为 unknown。
- Base：whole impure 且至少一对 `different_identity` -> 标为 boundary-localizable，交回
  已有切分流程，不进入 distributed conflict 输出。
- Base：没有 different 但存在 uncertain -> 标为 boundary-uncertain，继续断开。
- Bad：以相邻 same 的传递闭包覆盖 whole impure 结论，直接晋升为 pure atom。
- Bad：随意选择中点切开并把左右片段当成已确认身份一致。

### 6. Tests Required

- 覆盖 whole impure + N-1 all-same，断言零丢观察、活动 atom key 为 null、训练关闭、
  重复构建逐字节一致。
- 覆盖存在 confirmed-different 的 localizable 分支和存在 uncertain 的 boundary-uncertain
  分支，断言二者都不输出 distributed-conflict unresolved observation。
- 删除任一相邻对，断言 coverage mismatch 并失败关闭。

### 7. Wrong vs Correct

```text
Wrong:  whole=impure, adjacent=[same,same,same,same] -> 按传递性标成 pure
Correct: 证据相互冲突且无可信切点 -> 五个观测保留，但整段 identity=unknown、禁止训练
```

## 整轨完整性与 detector 覆盖审计合同

### 1. Scope / Trigger

- whole-track 完整性结果已通过 package、题目全集、evidence tree 与提交 binding 校验后，
  需要和同一冻结 tracklets 上的 gap/continuous prediction 对账时触发。
- 该审计只回答候选落在哪类整轨上，不把整轨粒度结论冒充精确边界 Gold。

### 2. Signatures

```text
evaluate_track_integrity_detector_coverage.py
  --integrity-result PATH
  --gap-predictions PATH
  --continuous-predictions PATH
  --output PATH
```

### 3. Contracts

- `pure_track` 上的任一 boundary candidate 输出
  `outcome=provisional_false_positive`；整段已确认不换人，因此候选边界不成立。
- `impure_track` 上的 candidate 只输出 `requires_boundary_localization`；它可能没有命中
  实际变化点，不能直接算 TP。
- `uncertain` 与未进入整轨复核的 raw track 分别输出 `excluded_uncertain_track` 与
  `excluded_unreviewed_track`，不得进入指标分母。
- 输出必须保持 `candidate_precision=null`、`detector_boundary_recall=null`；只允许报告
  impure raw track 是否至少有候选的 track-level coverage，并列出无候选 impure keys。
- 审计固定 `advisory_only=true`、`gold_eligible=false`、
  `production_change_allowed=false`、`training_allowed=false`。

### 4. Validation & Error Matrix

- integrity result 的 manifest、submitted decisions 或 audit checksum 不匹配 -> 拒绝。
- integrity audit 不是 provisional single review，或允许 Gold/生产/训练 -> 拒绝。
- audit 的 track key 重复、label 非法、summary 计数与 tracks 不一致 -> 拒绝。
- audit 内 package manifest/decisions checksum 与归档链不一致 -> 拒绝。
- gap 与 continuous 的 tracklets checksum 彼此不同，或不同于 integrity package -> 拒绝。
- prediction summary candidate 数量不等于事件数组，或 continuous candidate 缺 marker ->
  拒绝，不静默跳过。

### 5. Good / Base / Bad Cases

- Good：pure track 上 7 个 candidate -> 7 个 provisional FP，precision/recall 仍为 null。
- Base：impure track 上存在 candidate -> 记为待定位；完成独立边界复核前不算 TP。
- Base：impure track 无 candidate -> 显式列入 unresolved impure track。
- Bad：看到 impure track 上有任意候选，就把该候选当 TP 并报告 boundary recall。
- Bad：把 uncertain track 当 pure，借此扩大 FP 分母或训练样本。

### 6. Tests Required

- 覆盖 pure/impure/uncertain/unreviewed 四种 candidate outcome，断言 boundary precision
  与 recall 都为 null，impure track coverage 只在 impure 分母非零时定义。
- 相同输入独立构建两次，manifest 与 coverage report 必须逐字节一致。
- 覆盖 prediction tracklets checksum 不同、integrity artifact 被修改、summary 与 tracks
  不一致三类 fail-closed 分支。

### 7. Wrong vs Correct

```text
Wrong:  whole-track=impure + detector has candidate -> candidate TP / boundary recall +1
Correct: 只标 requires_boundary_localization；边界独立复核前 precision/recall 均为 null
```

## 未覆盖混轨的首轮匿名二分合同

### 1. Scope / Trigger

- whole-track 普查确认 raw track 为 `impure_track`，且冻结 detector 没有在该 raw track
  上提出任何 candidate 时触发。
- 这是 label-informed 的粗定位入口，不是 detector 评估，也不把机械中点解释成身份边界。

### 2. Signatures

```text
bisect_unresolved_impure_raw_tracks.py
  --tracklets PATH
  --integrity-result DIR
  --localization-selection PATH
  --output DIR
  [--min-child-observations 2]
```

### 3. Contracts

- integrity result 必须通过 manifest、归档 decisions、audit、whole-track package 与 raw
  tracklets checksum 链；只读取 package 冻结 `frame_window` 内的观察。
- localization selection 必须为 `label_informed_selection=true`、
  `held_out_evaluation=false`，且 candidate-covered 与 unresolved 两组不重叠并完整覆盖
  audit 中全部 impure raw track；本入口只处理 unresolved 组。
- 每条目标 raw track 先匿名化为 root atom：活动 `gid/team` 改为
  `source_gid/source_team`，保留 `source_tracklet_key`，并固定
  `identity_eligible=false` / `training_allowed=false`。
- 至少可分为两个各含 2 个观察的 root 才做 1 次无损中点二分；child 使用新的匿名 key，
  但中点不是 boundary，所有 child 都必须重新做 whole-segment purity review。
- 太短的 impure root 不强拆：观察原样写入 unknown 输出，活动 `tracklet_key` 与
  `track_atom_id` 为 null，之后进入穷举相邻对定位。
- manifest 同时绑定匿名 root 与初始 child，使 lineage follow-up 可把本 manifest 既作为
  root source 又作为第一轮 bisection；`atoms` 列出全部匿名 root，`parents/children`
  列出首轮拆分，后续递归继续复用通用 purity bisection。
- `detector_boundary_recall` 始终为 null；目标观察必须满足
  `child_observations + unresolved_short_observations = root_observations`，且
  `dropped_observations=0`。

### 4. Validation & Error Matrix

- integrity result 任一 checksum、binding 或训练/生产安全标志不符 -> 拒绝。
- raw tracklets checksum 不等于 whole-track package 输入 -> 拒绝。
- package 的 frame window、review case、short-track 数或 audit 覆盖与实际观察不一致 ->
  拒绝。
- audit 的 observation/gap count 与冻结窗口实际观察不一致 -> 拒绝。
- selection 引用的 integrity/gap/continuous artifact 被修改 -> 拒绝。
- selection 漏掉 impure key、包含非 impure key、unresolved 与 candidate-covered 重叠或
  summary 不一致 -> 拒绝。
- selection 没有 unresolved impure track -> 拒绝，不生成空 root/bisection lineage。
- 匿名化后二分与 unknown 输出观察数不守恒 -> 拒绝，不写可用 manifest。

### 5. Good / Base / Bad Cases

- Good：6 条无 candidate 的 impure raw track、480 个观察 -> 6 个匿名 root、12 个 child、
  480 个 child observation、0 dropped；等待 12 段 purity 复验。
- Base：3 个观察的 impure root 无法保证 2+2 -> 3 个观察全部进入 unknown，不机械切半。
- Base：某 impure track 已有 frozen candidate -> 留给候选聚焦裁决，不重复进入本入口。
- Bad：按 owner 的 impure 标签直接把中点记为 `different_identity`。
- Bad：只输出左右 child，却没有保存 root/parent lineage，导致后续 sibling join 无法复核。

### 6. Tests Required

- 合成 pure/impure/uncertain/unreviewed scope，断言只物化 unresolved impure root。
- 断言活动 team/gid 已移除、source provenance 保留、child 禁止身份/训练、短 root 为
  null-key unknown。
- 断言 root/child/unresolved 观察守恒、重复构建所有输出逐字节一致。
- 覆盖 selection scope 缺失、selection 输入被修改、raw tracklets 被修改的 fail-closed
  分支。

### 7. Wrong vs Correct

```text
Wrong:  whole=impure, detector=miss -> 在中点自动写 different 并生成左右身份
Correct: 只做匿名无损 2-way partition；复验 child purity，再定位和复核所有 sibling joins
```

## 跨帧率盲选与 detector bundle 合同

### 1. Scope / Trigger

- 新比赛的源 FPS 与冻结 detector 的参考 FPS 不同，仍需保持相同真实时间长度的选窗、gap
  上下文和 continuous 稳定窗口时触发。
- 只要同一素材历史上已有 prediction，即使没有人工身份标签，也不能称为最终 unseen test；
  必须按暴露等级降级为 parameter-frozen cross-domain audit。

### 2. Signatures

```text
freeze_fps_aware_track_atom_audit.py
  --competition CBA --game-id ID --video PATH --tracklets PATH --shots PATH
  --video-frames N --fps FLOAT --exposure-tier TIER
  [--reference-fps FLOAT] [--top-k N] [--frame-samples PATH]
  --output PATH

detect_track_atom_boundaries.py
  ... [--gap-saturation-frames N]

validate_fps_aware_detector_bundle.py
  --selection PATH --materialization PATH
  --gap PATH --continuous PATH --output PATH
```

### 3. Contracts

- `time_contract` 的参考 FPS 默认为 `25.019607843137255`。frame span 按
  `target/reference` 做 half-up；每侧 sample count 按 `N-1` 个时间间隔缩放后再加 1，
  不能直接把 N 乘比例。score/appearance threshold 不随 FPS 改动。
- 本项目入口固定要求 `competition=CBA`，并把该字段写入 selection；非 CBA 素材必须在
  冻结前失败关闭，不能因技术上可解码就进入审核、训练或项目进度统计。
- selection 只能读取 video/shots/tracklet geometry、observed team、gap/churn；必须先输出
  `detector_outputs_opened=false`、`identity_labels_opened=false`、`labels_used=false` 的
  checksum-bound 冻结报告，再生成帧或运行 detector。nonlive shot 必须排除。
- exposure tier 只有 `unseen`、`unreviewed_predictions_only`、`reviewed_or_tuned`；只有
  `unseen` 可得到 `final_test_eligible=true`。后二者分别降级为跨域参数冻结审计和开发审计。
- materialization 必须精确覆盖选中闭区间，每帧写入 checksum。bundle validator 必须重算
  每张帧图 checksum，并校验 selection、materialization、tracklets、帧范围、目标 FPS 参数、
  冻结阈值和 detector 缺图/描述子统计。
- bundle 和 candidate-only review 始终保持 advisory-only、禁止训练和生产；候选人工结论
  只能给 provisional precision，未做 whole-track 全覆盖前 recall 继续为 null。

### 4. Validation & Error Matrix

- shots 未唯一、连续覆盖 `[0, video_frames-1]`，或没有 live shot -> 冻结失败。
- FPS、视频帧数、exposure tier 非法，或任一输入不存在 -> 冻结失败。
- `competition` 缺失或不是 `CBA` -> 冻结和 bundle 校验均失败。
- selection 在 detector/review 之前没有四个安全 flag，或历史 predictions 被声明 unseen ->
  拒绝作为有效 bundle。
- materialized frame 缺失、区间不精确或任一 checksum 改变 -> bundle 失败。
- detector 的 tracklets checksum、frames dir、frame range、FPS-scaled 参数或冻结阈值不符 ->
  bundle 失败。
- gap appearance unavailable 非 0，或 continuous 缺图/appearance unavailable 非 0 ->
  bundle 失败，不把缺证据事件交给 reviewer 猜。

### 5. Good / Base / Bad Cases

- Good：参考 25.0196 FPS 的 121 帧窗口迁移到 50 FPS 后为 241 帧；continuous 的
  context/guard/min-context/separation 为 7/4/5/16，gap 为 5/2/20。
- Base：素材从未有 prediction 或 review -> 可作为 frozen-test candidate，但仍需后续 Gold。
- Base：素材只有旧 prediction、无人审 -> `unreviewed_predictions_only`，可做参数冻结跨域
  诊断但 `final_test_eligible=false`。
- Bad：50 FPS 仍用 121 帧、context=4；实际只看一半时长，却把差异解释成跨域泛化。
- Bad：因为无人标注就把已有 prediction 的素材重新命名为 unseen test。

### 6. Tests Required

- 断言 50 FPS 的 selection/gap/continuous 目标参数和 `N-1` sample-count 公式。
- shots 有重叠、缺口、越界或 coverage 不全时必须失败关闭；frame sample 只覆盖冻结区间。
- bundle 覆盖正确输入、参数漂移、帧内容被修改、错误 frame dir、缺图/描述子不可用。
- 冻结器与 bundle validator 都必须覆盖非 CBA 输入的 fail-closed 回归。
- 正式 artifact 重复运行报告逐字节一致，并断言公开 review 只含 candidate、没有 label/score。

### 7. Wrong vs Correct

```text
Wrong: 50 FPS 仍沿用 25 FPS 的帧数参数；已有预测但无人标注 -> 宣称最终 unseen test
Correct: 按真实时间缩放帧参数、冻结后再开 detector；按 exposure 降级且 final_test=false
```

## 当前证据范围

gap detector 只审计 raw track 的恢复缺口；连续 detector 以边界两侧稳定窗口和遮挡
保护带提出相邻帧 change-point 候选。球衣颜色、观察队伍、脚点运动残差和框尺度变化
都只是证据，不是身份真值。同队同制服交叉、长出画恢复和精确身份归属仍未覆盖。

gap 与 continuous v1 参数在 window 2 后冻结，后续窗口必须按先冻结盲选区间、再盲跑
detector、最后打开独立人工 Gold 的顺序执行。window 4 已完成该顺序；window 5 已冻结
并回收 whole-track 单审：14 pure、0 impure、2 uncertain。8 个 continuous candidate 中
7 个落在 pure track、1 个落在 uncertain track，因此只确认 7 个 provisional FP；没有
正例且 uncertain 不可强判，window 5 precision/recall 仍为 null，也不得回调阈值。

跨比赛 CBA3 f323–443 的 whole-track 普查为 11 pure、6 impure、4 uncertain；冻结 detector
的 2 个 gap candidate 分别落在 pure 与 uncertain track，6 条 impure 全部无 candidate，
track-level impure coverage 为 0%。这证明当前 gap/continuous 规则没有跨比赛泛化，不能
靠 Window 5 无正例结果晋升。6 条漏检混轨的 480 个观察已完成多轮无损二分、终端相邻对
和 29 个 cross-leaf join 复核；保守重放只应用 17 条两端均安全的 same join，得到 15 个
provisional component、445 个已分组观察，另外 35 个观察保持 unknown，零 dropped。该结果
仍是单审、identity/training 关闭的 Gold-0 诊断，不是生产 global ID 或可直接训练的数据。

最终裁决修正了早期乐观结论：continuous detector 的 window 2 候选审计为 0 个已确认
TP、7 FP、1 uncertain；uncertain 只能触发安全切分，不能算模型 TP。gap detector 在
14 个已复核 gap 上为 2 TP / 0 FP / 3 FN / 9 TN，已知正例 recall 40%，但未复核的
21 个 gap 仍可能含漏报，因此不得外推整窗完整 recall。两者都不能晋升或自动切轨。

Window 2 endpoint KPR GPU embedding 覆盖仍为 122/122，但 final atom 对账发现旧的同侧
raw-track pool 跨过已裁决的 different 边界，因此旧 pooled AUC=0.725 只能作为被纠正的历史
诊断，不能作为 hard-negative 或跨比赛比较依据。只取 checksum-bound 精确 anchor 重算后，
21 个 eligible case 的 rank AUC 为 0.9875；5 个 different 为 0.346569–0.529145，16 个
same 为 0.096347–0.393923，仍有重叠，threshold 继续为 null。

CBA3 保守 component 已建立新的 label-separated KPR 审计：32 条 reviewed relation 中
18 same + 3 different 的两端都在安全 component，6 uncertain 和 5 条触及 unknown 的
same 被排除。187/187 sample 有 pose、embedding 和 target prompt。CBA3 单帧端点与质量
加权多帧池化的 AUC 都为 1.0，但多帧没有新增排序收益；该结果仍是 provisional single
review。跨比赛现统一为精确 endpoint anchor：42 条 case 的 AUC 为 0.988971，same 最大
0.393923、different 最小 0.346475，仍不完全分离；用 CBA3 单 anchor 中点 0.306265
迁移到 Window 2 为 5 TP / 2 FP / 0 FN。不同人没有漏掉也不能掩盖同人误切风险，因此不
产生生产阈值，standalone generic KPR 继续只作为篮球专用时序身份模型的 weak evidence。

CBA3 又利用同帧互斥硬约束建立 15 对同队空间分离 hard negative，并从 9 个有足够观察的
component 建立 disjoint same pair；共 24 对、237 个匿名 sample、48 个 sequence，35 个
unknown 观察继续排除。bb198 以单 CPU 核低优先级从冻结 CBA 原视频物化 108 帧，GPU pose、
KPR 与 target prompt 均覆盖 237/237，无 CPU fallback。质量加权时序 KPR 的 AUC 为
0.844444：15 个 hard negative 中 11 个不高于 same 最大距离，9 个 same 中 3 个不低于
hard-negative 最小距离，分布明显重叠；`threshold=null`，通用 KPR 仍只能作为 weak evidence。

## 跨 raw connector development benchmark 合同

- connector 准确率必须消费真实跨 `source_tracklet_key` 的 reviewed same/different；人工切半、
  同 raw gap 和号码伪标签只能是 proxy，不得替代 cross-track Gold。
- 候选全集若只覆盖有既存特征的 component，必须同时写
  `candidate_universe_complete_within_frozen_feature_scope=true` 与
  `global_candidate_universe_complete=false`；模型/team 分数只可排序，不能先过滤再用同一 Gold
  声称候选召回完整。
- 单 reviewer 只有用户明确批准时才允许作 development Gold，review tier 固定
  `owner_single_review`、`independent_dual_review=false`；uncertain 和传递闭包仍冲突的 same edge
  必须排除，不得脚本猜标签。
- 同帧 different 逻辑负样本必须先排除重复检测：只有 bbox `IoU<=0.10` 且中心距至少
  `0.50` 个平均框高才进入 spatial hard negative；不同 component 本身不够。
- 每种 connector 同时报**直接 pair metrics**和把 same edge 当身份等价关系后的
  **equivalence-closure metrics**。晋升安全以 closure wrong merge 为准；禁止只报逐边 precision，
  因为多个零散 edge 可能经传递闭包制造额外错并。
- 无约束 pairwise baseline 还必须报告 closure 内违反多少 spatial hard negative；constraint
  graph 按 same-score 顺序尝试 union，并在任一 hard-negative 节点对将进入同一 component 时
  阻断，记录 blocked edge 及阻断对。
- leave-one-game-out 的 feature model 与 threshold provenance 分开写。只在其他场选 threshold，
  但底层模型曾用该 held game 的 proxy 数据时，只能声明 `game_disjoint_threshold_selection=true`，
  不得声明整个 feature model game-disjoint。
- 在全部 development Gold 上拟合/调阈值又在同一批 Gold 计分的结果只能放
  `development_oracle`；即使 wrong merge=0，也固定 `production_promotion_allowed=false`。
- 任何组合方法都要分别记录哪些部分在新 Gold 前冻结。已有 score/threshold 预先冻结，不代表
  后加的 team hard reject 或约束组合也属于 pre-frozen 方法。
- 输出绑定 source candidate、owner Gold、hard-negative ledger、模型/config 与逐 pair prediction
  checksum；固定 `test10_opened=false`、`unseen_claim=false`，未另获批准不得读取 test10。

### Tests Required

- 合成三场且每个 LOO train fold 同时含 same/different，验证 zero-wrong-merge threshold 用
  `nextafter(minimum_different_score, -inf)` 排除边界 tie。
- 构造 A-B、B-C same candidate 与 A-C hard negative，断言 constraint graph 接受第一条、
  阻断第二条，closure hard-negative violation=0。
- 篡改 candidate/Gold/model 任一 checksum、score 无法由绑定模型复算、scope count 不一致、
  输出目录已存在或路径含 test10，均失败关闭且不写新输出。
- 相同冻结输入重复运行逐字节一致；报告必须保留 owner-single-review、global scope incomplete、
  production/training disabled 与 unseen false。

## Full-track splitter development benchmark 合同

- splitter 必须消费 7 场 Gold 的完整 7896 observation / 144 raw track，不得用 connector
  review 的少量端点 crop 或不足 DBSCAN `min_samples` 的示意帧冒充 full-track 实验。
- 原帧必须由 materialization manifest 逐帧 SHA256 绑定；特征抽取只接收 game/raw/frame/bbox，
  不得把 `identity_component_id`、temporal pair label 或 held verdict 送入模型。
- GTA 复现必须绑定官方 commit、`generate_tracklets.py`、`refine_tracklets.py`、OSNet source 与
  SportsMOT weight，按官方 `StandardScaler -> cosine DBSCAN -> noise reassignment -> max_k`
  语义运行。官方默认迁移、LOO 选参和 all-development oracle 必须分表。
- 94 clean temporal pair 只检验已审边界，不足以证明“没有过切”。安全门还必须遍历 137 个
 完整 Gold component：同一 component 的 observation 若落入多个预测 cluster，即记
  `fragmented_component`；偏离该 component 多数 cluster 的 observation 计
  `wrong_cut_observation`。任一 LOO held game 出现 component fragmentation，自动切轨关闭。
- 没有 clean temporal pair 的游戏仍必须进入 component safety fold；不得因 pair 分母为 0
  从 LOO 删除。7 个 questionable held 只列诊断，不参与选参或主分。
- unknown transition 不当正/负标签，但必须守恒；输出 observation 数必须等于输入 7896，
  同时报告 eligible track、split track、output cluster 和相邻 observation cluster 跳变数。
- 在全部 development Gold 上选出的 zero-wrong-cut 点只叫 development oracle，即便找到真切点
  也固定 `production_promotion_allowed=false`；只有 game-disjoint held 汇总同时满足 boundary
  wrong cut=0、fragmented component=0，才允许提出下一轮冻结候选。
- GPU 抽取必须在隔离环境显式验证 CUDA，不能无提示降级 CPU；相同冻结 cache 的 evaluator
  至少连续三次逐字节一致。所有 manifest 固定 `test10_opened=false`、training/production
  disabled、`unseen_claim=false`。

### Multi-cue change-point 特征与独立证据合同

- multi-cue splitter 必须扫描每条 raw track 的全部相邻 observation，并分别报告 full-scan
  候选和已审 temporal-pair 端点证据；pair 两侧才存在的号码读号不得伪装成 full-track
  change-point cue。本轮冻结输入为 7896 observation / 144 raw track / 7270 个可计算边界。
- 所有 appearance、固定几何躯干颜色和 pose 区域颜色必须从 materialization manifest 绑定的
  exact JPEG 抽取；bbox 相同但 JPEG checksum 不同的旧缓存一律拒绝。当前 pose 抽取覆盖
  7855/7896 observation，其余保持 missing，不得填成相似或不相似证据。
- legacy team 是 forced binary A/B，frame gap、长跨度 velocity extrapolation 和单次 team flip
  都不具备独立 hard-cut 资格；它们只能做诊断或候选排序。号码只有 full digits、足够质量、
  一致性和时间/姿态分层同时满足时才可作独立证据，否则保持 unavailable。
- 固定躯干 HSV 与 pose shoulder-hip HSV/Lab 都主要表达球衣颜色；两者即使在 LOO 上达成
  zero wrong cut，也仍属于相关证据，不满足“至少两类独立证据”晋升门。
- 当前 7 场 LOO 的通用多线索 grid 为 3 wrong / 1 true；OSNet anchor + 双颜色共识为
  1 wrong / 1 true；双颜色局部化共识虽为 0 wrong / 1 true，但独立性门失败。因此
  `automatic_split_enabled=false`。全 development 上事后得到的严格阈值可登记为下一 unseen
  候选，但不得回写成 LOO 成绩或据此开启生产。
- 所有 multi-cue 报告继续固定 `test10_opened=false`、training/production disabled 和
  `unseen_claim=false`；wrong cut 非零或证据独立性失败时只允许 advisory 输出。

## 窗口级匿名所有权求解合同

### 1. Scope / Trigger

- 风险窗口内已经有 anonymous identities、raw detections/tracklets 与可选
  forward/backward SAM masks，但不能再逐身份独立选主时触发。
- 本求解器只做 advisory 窗口分配；`0` 个相对 raw tracker 的冲突不得写成真人身份正确。

### 2. Signatures

```text
gate_human_player_seed.py
  gate_human_player_seed(evidence) -> HumanSeedDecision

window_joint_anonymous_ownership_solver.py
  solve_window_joint_anonymous_ownership(frames, ...) -> WindowOwnershipReport
  require_complete_window_decisions(report, frame_start, frame_end, identity_ids)
```

### 3. Contracts

- 种子必须先过 human/player gate：player detector 或可靠 pose containment 才能进入
  身份池；hoop/board/advertisement/role reject 输出 `non_player_or_unavailable`。
  缺失 court 不是负证据；缺失 pose 不能单独拒绝 player detector。
- 同一帧全部身份与全部 eligible 实例一次 Hungarian 求解；禁止两个身份占用同一实例。
- 不能为了凑满 10 人强配。无足够运动/外观证据时该身份 `dormant`。
- `cannot-link`、外观冲突不得写入 appearance memory；冲突只冻结，不换人。
- 换主必须连续 `switch_confirm_frames` 且具备 margin；单帧优势只能
  `pending_hysteresis`。
- 审核视频物化前必须 `require_complete_window_decisions`；F90–F177 这类闭区间缺任何
  一帧或任一身份决策都失败关闭，不得 silently 丢掉后段框。
- 报告必须分开 `tracker_consistency_conflicts` 与 `physical_owner_review`。后者在没有
  owner 真人复核前保持 `null`，且 `physical_identity_claimed=false`、
  `identity_assignment_allowed=false`、`test10_opened=false`。

### 4. Validation & Error Matrix

- 重复 identity/instance id、非法 seed_status、窗口内身份集合变化、帧号非严格递增 ->
  拒绝求解。
- 物化范围与求解结果帧列表不一致，或某帧缺少身份决策 -> 拒绝出视频。
- 非人 seed 被分配、双占同一实例、冲突帧更新 memory 都记为 invariant 失败，不得晋升。

### 5. Tests Required

- hoop/board 假种子不能进池；缺 court 不拒绝真人 player seed。
- 两人抢同一实例时恰好一人 dormant，collision=0。
- 单帧外观互换不能换主；连续确认后才允许 switch。
- 10 个身份只有 7 个真人实例时 assigned=7、dormant=3、forced=0。
- tracker 与 assigned instance 不一致只增加 tracker-consistency，不宣称 physical identity。
- 截断到 F170 的窗口对 F90–F177 物化失败关闭。
- 打乱输入身份/实例顺序后分配结果逐身份一致。

### 6. Wrong vs Correct

```text
Wrong: 逐人选 SAM mask，再用 expected raw tracklet 声称 0 wrong-owner
Correct: 全体一对一 + human seed gate + hysteresis；tracker-consistency 与 physical review 分列
```

## 晋升条件

迁入 `consumers/` 或改变默认 tracking 前至少满足：

1. 在多个冻结窗口上报告边界 recall、precision 和未覆盖事件；
2. 污染边界召回达到任务 Gate，同时轨迹召回下降不超过 2pp；
3. 候选均经过 Gold 审核，且 atom 内身份纯度达到目标；
4. 连续三次输入相同的运行结果字节一致；
5. 明确 unknown/unreviewed 的传播和回滚路径。

## Quality Check

- 窗口级所有权求解必须覆盖：非人 seed 拒识、同实例双占、单帧 hysteresis、
  不凑满名单、截断物化失败关闭，以及 tracker-consistency 不得冒充 physical identity；
- 最小合成测试覆盖：明显换人、同人缺口、连续无缺口；
- 真实窗口只报告 smoke/held-out 范围内的结论，不外推整场；
- 报告包含输入 checksum、参数、候选数和 appearance unavailable 数；
- detector 评估必须区分“已复核 gap 子集 recall”和“continuous candidate-only
  precision”；未复核 non-candidate 不得被当作 TN，`uncertain` 不得被算作 TP；
- GPU endpoint 审计输入必须冻结 detector 使用的左右 descriptor frames；feature
  extractor 只接收无标签 samples，最终标签和 detector outcome 保存在独立私有 ledger；
- endpoint KPR 必须通过 `nvidia-smi` 和最小 CUDA tensor Gate，CUDA 不可用时直接失败，
  不得静默 CPU fallback；CPU 解码线程限制为 1–3，embedding/visibility 批量回传；
- KPR 只在本地与私有 ledger 对账；window 2 允许提出一个待冻结阈值的前提是 5 个
  confirmed different 与 16 个 same 完全分离、无特征缺失且 endpoint prompt 全覆盖，
  随后只能去 window 4 盲测；
- 若 endpoint KPR 未满足上述前提，报告必须输出重叠分布、`threshold=null` 和明确的停止
  决策；不得在同一开发窗口继续调参、将 AUC 信号冒充可用关联规则，或启动 SAM/自训练；
- 新 held-out 窗口必须在 detector/review 之前仅按冻结 observation geometry、observed
  team、gap 和 track churn 确定；selection report 必须绑定输入并明确
  `labels_used=false`、`review_opened=false`、`detector_outputs_opened=false`；
- 跨 FPS 窗口必须按 `N-1` 时间间隔缩放 sample count、按 half-up 缩放 frame span，且
  score/appearance threshold 保持冻结；bundle 在交付审核前必须重算每张物化帧 checksum，
  对账 selection、frame range、frames dir、tracklets 与两个 detector 参数；
- 只要素材历史上已有 prediction，就不得作为最终 unseen test；即使没有人工身份标签，也
  必须记录 `unreviewed_predictions_only`、`final_test_eligible=false`，不得用改名洗掉暴露；
- selection report 的 `freeze_policy` 必须描述“先冻结所选区间，再打开 detector/review”
  的通用顺序，不得硬编码 `Window N`。选择器测试必须断言三个布尔字段均为 false、策略
  文案与窗口编号无关，防止复用选择器时生成名不副实的审计记录；
- held-out 盲审直接消费冻结 detector report 时必须显式启用 candidate-only，并拒绝缺少
  `boundary_candidate` 标记的通用 `events`，避免把 non-candidate 静默混入人工队列；
- 单轮 candidate-only 盲审只能报告 provisional candidate precision；未审 non-candidate
  时 recall 必须为 `null`，且不得将结果标为 Gold 或据此改变生产默认；
- whole-track 普查包必须绑定完整 tracklets、所需原帧和全部派生 crop 的内容 checksum；
  导入时重新校验 evidence tree、题目全集、唯一 ID、顺序、标签和 binding，任何 crop
  被替换都必须失败关闭；
- whole-track 页面测试必须断言默认 1 帧/秒、慢速档位和逐帧控件存在；模板速度或交互
  变化后重新生成 binding，旧页面和旧 localStorage 不得继续作为审核入口；
- 输出可重放且不含时间戳等非确定字段；
- 盲审包相同输入必须字节一致，公开页不得含首审答案或可反推出答案的原始标识；
- 盲审 package binding 必须包含实际 HTML template 的 SHA256；模板提示、按钮语义或
  交互变化后必须产生新 binding/localStorage namespace，禁止复用旧暂存答案；
- 浏览器暂存必须按内容 checksum 隔离，导出使用规范标签且保留 `uncertain`；
- 双审对账必须输出输入/输出 checksum、逐题 provenance 和可重放 disagreement queue；
- atom builder 必须移除活动全局身份、拒绝冲突 ledger，并在相同输入上字节一致；
- purity-guided 二分必须 checksum 绑定 source manifest、完整 purity audit 和对应 review
  package，精确覆盖 audit 内全部 parent；输出须证明 impure parent 的观察数与所有 child
  之和一致、`dropped_observations=0`，且重复构建逐字节一致；
- 终端相邻对定位必须 checksum 绑定 source manifest 和完整 purity audit；每个含 N 个
  观察的 impure child 必须恰好生成 N-1 对，连续对与断帧对使用正确 anchor，公开页不
  泄露 atom/frame 标识，且 `boundary_pair` 与 detector `boundary_candidate` 语义不得混用；
- lineage follow-up 必须 checksum 绑定 root atom、全部有序 bisection manifest 和相邻对
  audit；输出必须覆盖每个 sibling leaf join，并只在连续 uncertain edge 共享中间观察时
  生成 stable-endpoint bridge，同时列出被绕过的 ambiguous observation provenance；
- lineage component replay 必须验证 selection 到 purity/terminal/lineage decisions 的完整
  checksum 链，只传播安全两端的 same，并证明 component/unknown 观察守恒、零 dropped、
  identity/training 继续关闭且独立重复构建逐字节一致；
- component KPR 公开 samples 必须与私有关系/component membership 分离；远端派生帧需
  单独 checksum 绑定原视频；跨比赛合并必须使用相同的精确 endpoint anchor 口径，未经
  final atom scope 验证的 raw-track 多帧池不得参与比较，任一泛化 Gate 失败都保持
  threshold null；
- CBA simultaneous-component benchmark 的 different pair 必须有同帧互斥、稳定同队和
  空间分离三重证据；公开 GPU ledger 使用每 sample 匿名 handle，不得上传 component key。
  evaluator 必须对账 materialization -> pose -> KPR 完整链，单审结果无论 AUC 都保持
  Gold/训练/生产关闭和 threshold null；
- 文档显式列出同制服、连续漂移和不可观测性的限制。

## component source_team 回填合同

### 1. Scope / Trigger

- reviewed component 结果需要 observed team 证据(如 simultaneous-component
  benchmark 的稳定同队门),而冻结 review/Gold 链不含 team 值时触发。

### 2. Signatures

```text
backfill_component_source_team.py
  --competition CBA --component-result DIR --tracks-team PATH --output DIR
```

### 3. Contracts

- 输出是 advisory-only 派生副本:按 `(shot_id, tracklet_id, frame_idx)` 把
  `tracks_team.jsonl` 的 team∈{A,B} 写为 `source_team` provenance;冻结源目录只读,
  `identity_components.json` 逐字节复制,summary 原样继承,identity/training 关闭标志
  不变。
- 字段名固定 `source_team`(track-atoms 合同唯一认可的 team provenance 字段;
  `observed_team` 是 07-31 ad-hoc 回填的误用,simultaneous builder 不读)。
- fail-closed:任一观察缺 team 指派、同键冲突指派、team 值非法、输出目录已存在,
  均 exit 2 不写产物;manifest 以 sha256 绑定 source manifest 与 team 证据源。
- 派生副本只服务 simultaneous-component benchmark,不回写冻结 review/Gold 链。

## 双审 Gold 重放合同

### 1. Scope / Trigger

- 双审对账与裁决全部完成、Gold 标签账本(`gold-labels-v*`)已冻结后触发;把终版
  标签重放为 `independent_dual_review` tier 的 identity 组件。

### 2. Signatures

```text
consolidate_gold_labels.py
  --reconciliation FAMILY=DIR ... --adjudication-final DIR --output DIR

replay_gold_components.py
  --gold-labels DIR --component-result DIR --tracklets PATH
  --review-packages DIR --localized-manifest PATH --output DIR
```

### 3. Contracts

- 标签唯一来源是冻结 Gold 账本;账本合并必须精确覆盖全部已审题(对账 Gold、裁决
  落定、held uncertain 三类),held uncertain 永不得标 Gold,断链/漏题/孤儿裁决一律
  拒绝。
- 重放规则:Gold pure 叶子/轨迹成组件;`same_identity` join 只在两端均安全时 union;
  impure 叶子仅在穷举相邻对合同成立(全覆盖 N-1、≥1 different、无 uncertain)时保留
  终端碎片,否则整叶子 unknown;裁决翻转(pure→impure)的叶子直接落 unknown,不
  追加深耕。
- 组件固定 `review_tier="independent_dual_review"`、`provisional_single_review=false`、
  `identity_eligible=false`、`training_allowed=false`,不写 `global_person_id`;
  `training_allowed` 只能由 readiness Gate ready 后的显式人工决策打开。
- 全窗口闭合守恒:assigned + unknown = 窗口观察总数,dropped=0;组件不跨 raw
  track/root;相同输入双跑逐字节一致。

### 4. Validation & Error Matrix

- 账本任一来源 checksum 断链、题目缺失、uncertain 混入 Gold -> 拒绝。
- 叶子/轨迹/localized atom 缺 Gold 纯度、same join 跨 root、组件跨轨 -> 拒绝重放。
- 观察覆盖不全(写出数 != 窗口总数)、守恒不成立 -> 拒绝。

## 训练就绪 Gate 的失败关闭审计合同

### 1. Scope / Trigger

- 已有一个或多个 checksum 绑定的 CBA temporal identity benchmark package,需要判断
  其是否满足时序身份模型的训练就绪条件时触发。
- 本审计只读输入、只输出 advisory 报告:不训练、不改 label、不开放任何权限;Gate
  未通过时不得创建训练命令,也不得继续围绕 generic KPR 阈值做优化。

### 2. Signatures

```text
audit_temporal_identity_training_readiness.py
  --package DIR          # 可重复,审计一个或多个 benchmark package
  [--artifact-root DIR]  # 把 manifest 记录的绝对路径映射到 <artifact-root>/<原绝对路径>
  --output DIR           # 必须不存在;拒绝覆盖
```

CLI 退出码:`0` 全部 Gate 通过(ready);`1` 报告已写出但至少一条 Gate 失败
(not_ready);`2` 无法审计(输入缺失、checksum 不符、格式非法、输出目录已存在),
此时不产出 ready 报告。

### 3. Contracts

- 审计不得信任 manifest 自报值:package `outputs`、config、每个 source 的
  evaluation/manifest/private_cases/samples 及可选 sequence_scope report/rows 都必须
  对实际读到的文件重算 sha256 并逐字节比对;找不到或 hash 不符一律失败关闭(exit 2)。
- manifest 记录的绝对路径是冻结时的原始路径;实际文件可在保持路径结构的副本根下,
  用 `--artifact-root` 映射。原始冻结路径全程只读。
- Gate 失败不阻塞审计:报告必须列出全部 8 条 Gate 的通过与原因(不是遇到第一个失败
  就崩),但整体 ready=false 且 exit 1。只有"无法审计"才直接报错退出且不写报告。
- 报告固定写 `advisory_only=true`、`training_allowed=false`、`gold_eligible=false`、
  `production_change_allowed=false`,绝不反向打开源权限;输出 JSON 确定性
  (sort_keys、固定缩进、无时间戳),独立双跑必须逐字节一致。
- 8 条 Gate:`cba_scope_and_checksum_closure`(package/config/每个 source 显式
  `competition=CBA`,checksum 闭环)、`game_separated_splits`(至少 3 个按比赛隔离的
  game,显式分配 train/tune/test,同一 game 不跨 split)、`gold_review_tier`
  (train/tune/test 的 pair 必须达到 `independent_dual_review`;`development_audit`、
  `owner_adjudicated_development` 与 `provisional_single_review` 一律不合格)、
  `cross_split_leakage`(同 game/同 identity 组件/同 sample/同 sequence/同 source
  ledger/同 provenance case 跨 split,以及同 game 同 tracklet 帧区间相邻或重叠落入
  不同 split)、`tune_test_class_composition`(tune/test 各自同时含 same_identity 与
  `hard_negative=true` 的同队难负样本,不看总体类别数)、`sequence_frame_readiness`
  (每侧 8–16 帧才算目标模型数据就绪;4–7 帧记为 audit-only)、
  `training_allowed_closure`(任一输入仍 `training_allowed=false` 则保持 not_ready)、
  `output_hygiene_and_determinism`(输出目录事先不存在、报告无不确定字段)。
- identity 泄漏按 `same_identity` pair 对 sequence 做并查集;hard-negative 判定沿用
  seed 合同,审计只读 `private_pairs.jsonl` 已标记的 `hard_negative` /
  `hard_negative_reason` 字段,不重算距离、不改标签。

### 4. Validation & Error Matrix

- package 缺 manifest/必需输出账本,或任一 `outputs` checksum 与实际文件不符 ->
  exit 2,不写报告。
- config、source binding 或 sequence_scope binding 缺失、路径非绝对、文件不存在或
  sha256 不符 -> exit 2,不写报告。
- 任一 JSON 非法、JSONL 行非法或根不是 object -> exit 2,不写报告。
- 输出目录已存在 -> exit 2,目录内容保持原样。
- package/config/source 的 competition 缺失或不是精确的 `CBA` -> Gate 1 失败,
  报告 not_ready(exit 1),不降级为无法审计。
- 任一 Gate 失败 -> 仍写出完整报告,exit 1;报告自身权限字段永远为 false。

### 5. Good / Base / Bad Cases

- Good:3 场 game 分属 train/tune/test、全部 `independent_dual_review`、tune/test 各含
  same 与同队 hard-negative、每侧 8–16 帧、全部输入显式 training_allowed=true ->
  ready=true,exit 0;报告仍固定 advisory-only、训练/生产关闭。
- Base:当前 v2 seed(2 场、全部 development_audit、hard-negative=0、每侧 4–8 帧、
  training_allowed=false)-> 明确 not_ready,报告逐条列出失败 Gate,数据只保留审计。
- Base:只有 4–7 帧的 package -> 其余 Gate 可照常判定,但
  `sequence_frame_readiness` 失败,不得声称目标模型数据就绪。
- Bad:为了凑 ready 把 development_audit 改名 train、按 pair 随机切 split,或让汇总器
  把 `training_allowed=false` 的源反向打开。
- Bad:信任 manifest 自报 checksum 不重算,或把缺 competition 的 source 当 CBA 放行。

### 6. Tests Required

- 非 CBA、competition 缺失;package 输出/manifest binding/source ledger checksum
  tamper 全部失败关闭(exit 2 且不写报告)。
- 只有 2 个 game、全部 development_audit、source 的 training flag 为 false 时
  not_ready,且其余 Gate 判定不受影响。
- 同 game、同 identity 组件、同 sample、pair 跨 sequence split、provenance case 与
  相邻帧跨 split 泄漏逐条覆盖;tune/test 缺 same 或缺同队 hard-negative;只有 4–7 帧
  与超过 16 帧。
- CLI 失败码(ready=0 / not_ready=1 / 无法审计=2)、已有输出目录拒绝覆盖、独立双跑
  逐字节一致、`--artifact-root` 映射与副本篡改失败关闭。

### 7. Wrong vs Correct

```text
Wrong:  汇总器看到多数指标不错就写 ready=true,顺手把 training_allowed 打开
Correct: 任一 Gate 失败即 not_ready;报告永远 advisory-only,源权限只能由后续显式流程打开
```

## 时序 dataset adapter 合同

### 1. Scope / Trigger

- 已有 checksum 封闭的 CBA temporal identity benchmark package,需要把 pair 左右两侧
  的 observation 序列转成时序 encoder 可消费的 dataset 视图时触发。
- 在独立双审 Gold 与 game-level 冻结 split 完成前,adapter 只建立数据视图:不训练、
  不生成伪标签、不修改 package;训练消费必须以 readiness Gate 为唯一放行入口。

### 2. Signatures

```text
build_temporal_identity_dataset_adapter.py
  --package DIR --readiness-report PATH --mode {audit,training} --output DIR
```

CLI 退出码:`0` 成功;`2` 失败关闭(readiness report 缺失/不绑定本 package/
checksum 不符、package checksum 篡改、`--mode training` 遇到 ready=false、输出目录
已存在),此时不产出 dataset。

### 3. Contracts

- Gate 强制执行:加载 package 前必须读取 `--readiness-report`(readiness Gate 的
  `readiness_report.json`),并验证同目录 audit `manifest.json` 的
  `outputs.readiness_report.json` checksum 与 report 实际内容一致;report 的
  `packages[*].manifest_sha256` 与 audit manifest 的 `inputs.packages` 都必须恰好绑定
  本 package 的 manifest sha256,防止拿别的 package 的 ready 报告冒充。
- `ready=false` 时 `--mode training` 必须失败关闭;`--mode audit` 允许加载,输出固定
  `mode=audit`、`training_allowed=false`。`--mode training` 是唯一放行路径,且只在
  report `ready=true` 时成功,此时 dataset manifest 才写 `training_allowed=true`。
- 读 package 前重算 manifest outputs(samples/sequences/private_pairs)的 sha256 逐一
  比对,不信任自报值;package manifest 必须显式 `competition=CBA`。
- 8–16 输入合同:公开 `dataset_sequences.jsonl` 每条 sequence 输出按帧号排序的
  observation(frame_idx/bbox/detection_score/frame_sha256)与长度 16 的
  attention mask;不足 8 帧一律不 padded 复制帧,只置 mask 并计数
  `below_target_window`;超过 16 帧按 seed 合同保留靠近 anchor 的一侧(左侧末 16 帧、
  右侧前 16 帧)并计数 `truncated_to_target_window`。sequence 的左右侧由 pair 归属
  决定,同一 sequence 不得两侧混用。
- label、hard-negative 标志、review tier、pair membership、generic KPR distance 只能进
  私有 `private_labels.jsonl`;公开 feature ledger 逐行做 leak scan,出现
  label/pair/component/review 字段即失败关闭。
- 遍历顺序按 game/split/sequence/pair/sample 稳定排序;输出无时间戳;独立双跑逐字节
  一致;输出目录已存在拒绝覆盖。dataset manifest 绑定 package manifest checksum、
  readiness report checksum 与 readiness audit manifest checksum,并记录
  `readiness.ready` 与失败 Gate 清单。adapter 不授予 Gold:`gold_eligible` 恒为
  false,`pseudo_labels` 恒为 false。

### 4. Validation & Error Matrix

- readiness report 缺失、同目录 audit manifest 缺失、report 与 audit manifest checksum
  不符、report 不是 training-readiness 审计输出 -> 失败关闭。
- report/audit manifest 未绑定本 package manifest checksum(绑定 0 个或多个)->
  失败关闭。
- package 缺 manifest/必需账本、competition 非 CBA、任一 outputs checksum 不符 ->
  失败关闭。
- `--mode training` 且 report `ready=false` -> 失败关闭,不写任何输出。
- sequence 引用未知 sample、sample 缺 frame_idx/bbox、sequence 无 pair 归属或两侧
  混用 -> 失败关闭。
- 输出目录已存在 -> 失败关闭,目录内容保持原样。

### 5. Good / Base / Bad Cases

- Good:ready report + 3 场 game-separated package -> training 模式放行,manifest
  写 `training_allowed=true`,below_target_window=0。
- Base:v2 seed(ready=false)-> training 模式拒绝;audit 模式产出 38 条 sequence
  视图,15 条 below_target_window,全部 observation 原样保留不复制。
- Base:每侧 18 帧 -> 左留末 16、右留前 16,truncated_to_target_window 显式计数。
- Bad:拿另一个 package 的 ready 报告、篡改 report 后绕过 Gate,或把 4 帧序列复制成
  8 帧冒充目标窗口数据。
- Bad:把 label/hard-negative 写进公开 feature ledger 让模型输入侧看到答案。

### 6. Tests Required

- readiness report 缺失/缺 audit manifest/不绑定本 package/checksum 篡改均失败关闭;
  ready=false 时 training 拒绝、audit 放行且标志正确;ready=true 时 training 唯一放行。
- package checksum tamper 失败关闭;4–7 帧序列不复制帧、mask 正确、below_target_window
  计数;超 16 帧按侧截断并计数;公开输出 leak scan;双跑逐字节一致、输出目录拒绝
  覆盖、CLI 失败码。

### 7. Wrong vs Correct

```text
Wrong:  拿着某份 ready 报告就加载任意 package,或把 4 帧复制成 8 帧凑目标窗口
Correct: 先核对 report 链绑定本 package manifest checksum 再加载;不足窗口只 mask 不复制
```

## v3 时序身份模型验收合同(2026-08-02 冻结)

### 1. Scope / Trigger

- v3 seed readiness Gate ready=true 且 training_allowed 已开闸后,训练任何时序身份
  模型前的验收门槛;开训前冻结,任何人不得在看过 test 结果后修改本合同。

### 2. 考核协议

- 数据纪律:模型架构、checkpoint、超参、决策阈值的选择只许用 train(cba-test3-500)
  与 tune(cba-test5);test(cba-test4-shot4,33 对=12 same+21 同队难负)只在最终
  考一次。
- 决策阈值在 tune 上冻结(选取规则开训前写进训练记录),原样应用到 test,不得在
  test 上重选。
- **考不过即 test 作废**:test 一旦被评估即视为已看,下一次考核必须使用新的
  unseen 素材重新进场;禁止"看一眼再调"。
- 不达标不接入生产,维持 motion-only 现状,无降级。

### 3. 硬指标(test 一次性,全部满足才算过)

| 指标 | 定义 | 门槛 |
|---|---|---|
| 错并 | different_identity 对被判 same 的数量 | **0 / 21** |
| 错拆 | same_identity 对被判 different 的数量 | **≤ 1 / 12** |
| pair AUC | test 对距离排序 AUC | **≥ 0.90 且 > 0.7698**(generic KPR 同集基线) |

### 4. 报告项(不卡线,必须产出)

tune 同口径指标、逐对距离分布、失败对明细(帧区间+组件)、模型/阈值选择过程
记录(只用 train/tune 的证据)。

### 5. 评估脚本契约

- 输入:模型对 test 全部 33 对的 distance jsonl + tune 冻结的阈值;脚本逐对重算
  判定,复算 AUC,校验绑定(seed-v3 manifest 与 test source checksum)。
- 输出:三项硬指标 pass/fail + 明细,fail-closed(输入缺对/绑定不符拒绝判分)。

### 6. v1 考核结果(2026-08-02,一次性,已封存)

- 链路:`build_temporal_identity_embedding_cache.py`(复用三场 freeze 的 frozen-KPR
  逐帧 9x512 part embedding,checkpoint sha 绑定)→ `train_temporal_identity_head.py`
  (baseline-anchored residual head,264,834 参数;epoch 0 ≡ generic 基线;
  checkpoint/阈值只用 tune)→ `infer_temporal_identity_distances.py` +
  `evaluate_temporal_identity_model.py`(fail-closed)。
- tune(chosen epoch 8):AUC 0.9397(基线 0.9365)、错并 0/21、错拆 5/15,
  阈值 0.201356(zero_merge_max_recall,无回退)。
- **test(cba-test4-shot4):overall_pass=false** —— AUC 0.7857(<0.90,>基线
  0.7698)、错并 1/21、错拆 7/12,三条硬指标全挂。
- 后果(按合同 §2):test 已看即作废,下次考核必须用新 unseen 素材;维持
  motion-only 不接入生产。教训:44 对 train 上 transformer 头迅速过拟合
  (train loss→0.01 时 tune AUC 反降至 0.79),锚定残差只保证不劣于基线,
  小数据泛化缺口是主要瓶颈;产物 `outputs/temporal-identity-model-v1/`。

### 7. v2(运动特征融合)tune 结果(2026-08-02,未考 test)

- 结构:锚定残差不变,delta 路径并联运动通道投影(逐帧 12 通道:相对中心/
  宽高/速度/速率/加速度/面积变化率/方向,dt 加权),pair 级 8 维运动特征
  (连接外推误差、帧间隔、速率差/方向余弦/曲率差/面积比)经小 MLP 由
  tanh(pair_gate) 门控修正相似度;双 gate init 0,epoch 0 ≡ generic 基线
  (实测 tune AUC 0.936508 再次逐点复现)。269,668 参数,容量未加。
- tune 同口径对比(阈值规则同 zero_merge_max_recall,各自冻结):
  v2 AUC 0.9556 / 错并 0 / 错拆 4 > v1 0.9397 / 0 / 5 > generic 0.9365 / 0 / 6。
- 诚实结论:运动特征在 tune 上有真实但有限的增益;后段 epoch 依旧过拟合
  (tune AUC 跌至 0.75),增益来自前段 epoch(11)。**test 未跑任何推理**,
  是否过门槛要等新 unseen 素材进场后一次性考核;训练记录已写入下次考核
  建议(优先扩 train 对数,而非继续加容量)。产物
  `outputs/temporal-identity-model-v2/`。

### 8. v4(seed-v4 扩 train)第二次正式考核结果(2026-08-02,一次性,已封存)

- seed-v4:train 75 对(cba-test3-500 44 + cba-test6 31)、tune 36(cba-test5)、
  test 23 对(cba-test7,9 same+14 难负);结构同 v2(运动融合锚定残差,
  269,668 参数),cache builder 游戏集合改为 package 派生(4 场)。
- tune 同口径:v4 AUC 0.9556/错并 0/错拆 5 vs v2@v3 0.9556/0/4 vs generic
  0.9365/0/6 —— **train 44→75 对在 tune 上零增益**(AUC 持平,错拆 +1 属噪声)。
- **test(cba-test7):overall_pass=false** —— AUC 0.7540(<0.90,>基线
  0.7381)、错并 3/14、错拆 5/9,三条硬指标全挂;阈值 0.214297(tune 冻结,
  zero_merge_max_recall)。
- 后果(按合同 §2):test(cba-test7)已看即作废,下次考核须用新 unseen
  素材;维持 motion-only。结论:外观+运动的 pair 判定在难负上依然重叠,
  扩 31 对 train 不解决问题;v4 training-record 建议仍是可以继续扩 train
  到 100+ 对,但本次证据表明同方略小增量无效,下次进场前应评估是否需要
  判别目标/监督信号层面的新思路(更大标注量、序列级对比学习、显式时序
  一致性约束)。产物 `outputs/temporal-identity-model-v4/`。

### 9. v3(backbone 微调 + 号码通道)开发结论(2026-08-02,preview 不作验收)

- 外观主线:KPR backbone 篮球域 SupCon 微调(32 组件/1113 样本/54 难负边,
  冻结 Swin 前 3 级 + patch_embed,31.4M 可训,lr 1e-5,6 epoch,难负边优先
  PK 采样);epoch 0 锚定校验通过;tune temporal-pool AUC 0.9365→0.9429
  (best epoch 3)。头结构不变:base 吃冻结特征、微调特征只走门控 delta,
  epoch 0 ≡ generic 基线的硬保证成立(chosen epoch 141)。
- tune 同口径:v3 0.9460/错并 0/错拆 3 vs v2 0.9556/0/4 vs generic 0.9365/0/6
  —— **tune AUC 反降 0.01,错拆略好**。
- development preview(**已作废集,不作验收证据**):test7 v3 AUC 0.508
  (v4 0.754,基线 0.738)、test4 v3 AUC 0.623(v1 0.786,基线 0.770)——
  **微调 backbone 跨场次泛化失败**,tune(单场 36 对)选择规则保不住
  cross-game。训练曲线后段不再崩到 0.75(0.90 上下)但无实际意义。
- 号码通道:test7 双模型一致 55/459 样本,pair 面仅 2/23 对两侧有号,
  生效范围过小,无结论;train/tune 场次读号未补齐,通道在训练中全 0。
- 对 test8 的诚实预期:当前任何配置(KPR-only/运动/微调)在 unseen 集上
  预计仍难过 0.90;v3 证据表明小数据域微调方向在当前标注量下无效,
  维持 motion-only。产物 `outputs/temporal-identity-model-v3/`。

### 10. v6(seed-v6,tune 加厚 test5+test8)重训 tune 结果(2026-08-05,test9 未碰)

- seed-v6:train 75 对(cba-test3-500 44 + cba-test6 31,与 v4 相同)、
  tune 48 对(cba-test5 36 + cba-test8 12)、test 31 对(cba-test9,
  **2026-08-05 前已被 LR 考核用过,封存作废**)。结构同 v2(运动融合锚定
  残差;现仓库代码含号码三档 pair 特征,本 run 未给 number-assignments,
  通道全 0),269,764 参数。
- 纪律工程:test9 已封存且不再作为未来考场,本次把"严禁读取"做到缓存层——
  `build_temporal_identity_embedding_cache.py` 新增 `--exclude-game`
  (排除集合必须 ⊆ package 场次,否则 fail-closed;被排除场次的序列不进
  npz、其 embeddings.jsonl 全程无进程读取),v6 cache 只含 4 场
  (test3-500/test5/test6/test8,test8 embedding 为既有产物,零新 GPU
  提取)。训练脚本 record 的 data_discipline / tune-comparison note 改为
  从标签数据派生,不再写死场次名。
- tune 同口径(zero_merge_max_recall,48 对):**v6 AUC 0.9096/错并 0/23/
  错拆 13/25,与 generic 基线 AUC 持平(0.9096,错拆 14)**;chosen epoch
  11(并列 AUC 0.9096 取错拆少;epoch 0 锚同分错拆 14)。后段 epoch 依旧
  过拟合(tune AUC 跌至 ~0.68-0.75)。
- 分场切口(`training-v1/tune-per-game-cuts.json`):test5 36 对(v2/v4
  当年 tune 原班)v6 0.9397/0/5 **不如 v2 0.9556/0/4**(选择规则按 48 对
  tune 选了 epoch 11,该权重在 test5 单场上弱于 v2 的 epoch 11;号码特征
  入 pair MLP 使参数流形/RNG 消费变化,同种子不复刻 v4 轨迹);test8 12 对
  v6 与 generic 同为 AUC 0.85,整体冻结阈值下错拆 8/10——test8 same 对
  在 KPR+运动空间里大面积不可分。
- 诚实结论:v2 当年 +0.016 AUC 的增益是单场 tune 上的现象;tune 加厚到
  跨场(含 test8)后,训练头相对 generic 锚的增益归零(仅错拆 -1)。
  与 v4 结论互证:外观+运动 pair 判定的增益不随同方略操作(扩 train 几十对、
  加厚 tune)出现;瓶颈在判别目标/特征层,不在选择规则。产物
  `outputs/temporal-identity-model-v6/`。

### 11. v6-fused(KPR+运动+手工确定性特征三路融合)tune 结果(2026-08-05,test9 未碰)

- 结构:v2 锚定残差不变,手工确定性 pair 距离(d_shoe/d_face/d_knee_l/
  d_knee_r/d_skin/d_upperarm/d_prop,`build_handcrafted_pair_features.py`
  复用 `fit_deterministic_identity_lr.py` 剔脏+median 池化口径,train+tune
  123 对 7 维全非空)拼进 pair MLP(11→18 维,269,988 参数);pair_gate
  零初始化,epoch 0 ≡ generic 基线性质不变(pytest 逐点验证);缺值只许用
  train split 中位数填补。cache/adapter 与 v6 完全相同(sha 绑定一致)。
- tune(48 对,同规则):**fused AUC 0.9165/错并 0/错拆 13** vs v6 纯
  KPR+运动 0.9096/0/13 vs generic 0.9096/0/14 —— AUC +0.007(≈4 对次序
  翻转,噪声级),错拆不变。
- 分场:test5 fused 0.9429/0/5(v6 0.9397/0/5);test8 两者同为 0.85/0/8
  (整体冻结阈值下;generic 当场自冻 0.85/0/3)。
- **gate 解剖:chosen epoch 11 处 tanh(gate)≈-0.010、tanh(pair_gate)≈
  -0.011** —— 手工支路权重有训练痕迹(各维 L2 0.63-0.81,与运动维同量级)
  但门控把整路修正压到 ~1%,实质未启用;AUC 微增来自门控微调下的次序
  扰动,不是手工特征被真正用上。
- 诚实结论:在 75 对 train 上,融合头对强特征(手工 geo6 在 temporal-pairs
  考场 AUC 0.975)也只用出门控噪声级增益——瓶颈不在特征够不够强,而在
  小数据下门控残差结构学不动/不敢动。手工特征的价值仍走确定性 LR 路线,
  不是靠融进时序头。产物 `outputs/temporal-identity-model-v6/training-v2-fused/`。

## 号码锚定身份管线（number_anchor_pipeline.py）

- `number_anchor_pipeline.py`（子命令 `score-orientation` / `build-crops` /
  `read-numbers` / `assign`）：生产 tracklets → 朝向打分 → top-K 背向躯干裁剪 →
  subject-safety 多人重叠拒读 → roster 约束的两位数字读号 → 连续帧按 viewing bout
  去相关 → 唯一号码解释且所有 bout 无冲突才锁定 → role/team/purity 门 →
  `(team, number)` 互斥分组。
- **重叠默认是硬冲突，不是“双盒同一人”证据**：同队同号只在时间不重叠时自动视为
  回归；重叠必须保留 pending，除非精确到 tracklet pair 的人工 waiver。无 team、team
  频繁翻转、非 player/role_unknown 同样 pending。
- 单位数/残缺数字只有在队级 roster 留下唯一解释时才能投票；一个连续可见区间最多一票。
  任意第二号码解释触发 suspected-impure，不允许多数票覆盖冲突。
- strong-number 模式允许同一次连续可见过程形成机器锚，但必须同时满足：subject-safe、
  pose back-score/box-height 质量门、完整两位读号、最小帧跨度、至少两个固定时间桶、
  team-specific roster、无第二完整号码，以及 Wilson 重复一致性下界。它解决“连续 12 张
  一致读到 22 却被单 bout 压成一票”的过度保守问题；若一两张高质量图片读成另一完整
  号码则仍失败关闭，而不是用多数票吞掉疑似串人。
- Wilson 下界只量化重复读号的一致性不确定度，**不是**经过 named-player Gold 校准的号码
  正确率。没有 game-disjoint named-number Gold 时，报告必须固定
  `named_identity_calibration_available=false`、`production_promotion_allowed=false`；
  test11 owner-review smoke 只证明已知 t27/t2/t18/t17 夹具行为。
- 确定性特征 LR 只产 `rank-only` 人工队列 proposal，永不自动挂锚。test9 历史 t23→#14
  已证实为错挂，作为禁止恢复自动 attachment 的回归案例。
- 渲染 `obj_id` 是内部唯一整数，不再等于球衣号码；号码、队伍、决策层和源轨分别写
  `jersey_number` / `team` / `decision_tier` / `source_tracklet_id`，身份字符串写
  `identity_id`。跨队同号、pending raw id 与号码不再碰撞。
- `evaluate_number_anchor_gold_regression.py` 是单命令安全回归：checksum 绑定 7 场
  independent-dual-review Gold（137 component/7896 observation）、94 clean temporal
  pair + 7 held、test9 smoke 和 test11 人工失败夹具。报告必须写
  `test10_opened=false`；当前 Gold/temporal 的自动覆盖为 0（全 pending/rank-only），因此
  通过只证明安全不退化，**不代表全员身份准确率已达标**。
