# Basketball-SAM 最终执行交接（2026-08-07，面向能力较弱/便宜模型）

> **本文件是当前唯一权威交接。** 旧交接已原样保存到
> `SESSION_HANDOFF_HISTORY_2026-08-06.md`，只用于追溯历史，不能拿旧结论覆盖本文。
>
> **接手者先读第 0、0.5、1、2、3、13、17 节，再动任何文件。**
>
> 当前工作不是“已经全自动成功”，而是：已经把若干高风险自动模块做成了可复现、默认拒绝、
> 不会为了覆盖率强行认人的候选；下一阶段要补真正的号码/team/role Gold，随后才允许组合成全局身份图。

## 0.6. 2026-08-14 遮挡追踪收尾结论（最新，优先于后文旧基线）

本轮已经把 SAM2 从“全片先跑”改为**快追踪主路 + 风险窗口批量 SAM2 + 所有权拒识**的实验链：

- 在线 guard 能在 SAM mask 从预期 raw tracklet 跳到邻人时，从首个冲突帧拒绝 mask，连续冲突后只发一次 reseed；
- 14 个风险信号合并为 10 个事件、4 个 SAM2 batch，避免逐人反复跑；远端 4 batch 实测约 13.2 GPU 秒；
- post-conflict tracker-box reseed 约 12 GPU 秒，但反向穿越长遮挡仍会交换，不能直接晋升；
- 双向候选增加 expected-vs-competing tracker margin 后，机器相对 raw tracker 的 `wrong_owner_accepted=0/210`，
  但这**不等于相对真人身份零错**。

owner 对最终视频的否决结论必须保留：

1. F172 附近 P05 被显示成 P03，且画面只剩极少框；
2. 弱侧 P10/P07 曾短暂互换后又换回；
3. 远端球员长期无框；
4. P08 初始 seed 实际是篮筐/广告牌，不是人。

根因已经分层，不要把它误写成“再调一个 IoU 阈值即可”：

- **视频物化范围错误**：forward mask archive 只覆盖 F90–F170；F171–F177 对非本次 reseed 对象没有候选，
  所以“整个面板只剩一个人”主要是审核视频拼接缺口，不是完整管线真实 coverage；
- **评价代理错误**：当前 gate 只验证 SAM mask 是否贴合“预期 raw tracklet”。raw tracker 自身在遮挡后已经可能串人，
  因而 `0 wrong-owner accepted` 只能叫 tracker-consistency，不能叫 physical-identity accuracy；
- **缺少联合一对一求解**：现在逐对象、逐帧选 forward/backward，尚未同时约束 P01–P10 不能抢同一真人，
  也没有跨帧 hysteresis/状态机，因此可能短暂互换再切回；
- **缺少 human seed gate**：P08 篮筐/广告牌假种子说明 SAM2 的“分得稳定”不代表“它是球员”。种子必须先过
  player detector/pose/person containment/场内 role reject，失败则 `non_player_or_unavailable`，不能进入身份池。

因此该视频和双向 resolver 都是 **development diagnostic / owner rejected**，禁止作为 production baseline。
当前较干净的对照视频仍是：
`outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4`。

下一窗口的最小正确任务不是继续渲染补丁，而是实现一个窗口级联合所有权 solver：

1. 输入同一帧所有 anonymous identities、raw detections/tracklets、forward/backward SAM masks；
2. 先以 pose/person/场内门删除 P08 这类非人 seed；
3. 对身份×候选实例建立 cost matrix，加入 appearance memory、运动、mask、cannot-link；
4. 用 deterministic one-to-one assignment + reject/dormant，禁止两个身份占同一实例；
5. 加最短稳定期/hysteresis，单帧优势不能触发换主；
6. 用 F90–F177 **完整同范围素材**重新物化视频，分别报告 physical-owner review 与 tracker-consistency，
   不得再用后者冒充前者。

详细文件和复现证据：
`.trellis/tasks/08-06-automatic-identity-coverage/research/2026-08-14-sam2-ownership-handoff.md`。

## 0.7. 2026-08-14 窗口级联合所有权求解器（当前）

已落地纯函数实验构件，并已用完整 F90–F177 production tracklets 重新出片：

- `gate_human_player_seed.py`：player detector / pose 才能进池；篮筐、广告牌、role reject
  为 `non_player_or_unavailable`；缺 court 不是负证据。
- `window_joint_anonymous_ownership_solver.py`：窗口内全体身份一对一 Hungarian、cannot-link、
  外观冲突冻结 memory、`switch_confirm_frames` hysteresis、显式 dormant。
- `require_complete_window_decisions`：物化范围缺帧或缺身份决策即失败关闭，防止再出现
  F171–F177 被静默丢掉的审核视频。
- 新审核视频：`outputs/test9-window-joint-ownership-video-v1/test9-f090-f177-joint-owner-h264.mp4`
  **已被 owner 否决**，观感明显差于
  `outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4`。
  根因是丢掉 SAM 连续外形，又对 raw tracklet 做逐帧全局重分配，破坏了“先持有、不乱换人”。
  机器 invariant（collision=0 等）不能覆盖这次回退。该目录不是基线。

旧 `outputs/test9-bidirectional-sam-ownership-video-v1/` 仍是 owner rejected。
当前对照继续是 `outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4`。
owner 指出该片末段 P14/P15 是跟丢后错误新发号，以及 F171/F175 P01/P03 合框后两人不再被单独框住。
当前试修视频：
`outputs/test9-safety-gated-anonymous-video-v8/test9-window-owner-hold-v8-h264.mp4`
P11（篮板/非球员）已去掉；P09 不再在 F182 被改成 P12（late1-3 是同一白人左移）；P03/P04 合框后仍经常没有第二个人形候选。

### 0.7.1 身份状态机（2026-08-14 当前，优先于 0.7 旧试修片）

纯函数合同已落地，**视频未过 owner**。

- 合成测试：`test_hold_identity_state_machine.py` 10 绿（P11 非人、P09 不断号、不发 P14/P15、
  合框不双占、分开后才接回、长冻框不画、邻人有自己 atom 不互删）。
- 最新试修片 `outputs/test9-safety-gated-anonymous-video-v11/`：**owner 仍判定满场疯狂闪框**。
  机器 isolated_off 下降和 F90–110 有 10 框，都不能当作修好。
- 对照基线不变：`outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4`。

下一任不要再开补丁片循环。先打“SAM 本帧有框 vs 状态机是否画出”诊断表，把渲染改回
“有 atom 人框就画、连续 N 帧才隐藏”，状态机只负责发号/拒非人/禁双占。

详细交接：
`.trellis/tasks/08-06-automatic-identity-coverage/research/2026-08-14-hold-identity-state-machine.md`。

---

## 0. 给接手模型的硬指令（不可自行解释或放宽）

1. 项目根目录固定为 `/Users/zhangwendong/basketball-sam`。
2. Python 一律用 `.venv/bin/python`；不要用系统 Python，也不要另装/升级项目依赖。
3. `test10` 是封存首考。**没有用户再次明确批准时，不得打开、读取、列目录、抽帧、跑脚本、看视频、搜索其文件名对应路径。**
4. 任何不确定身份必须保留为 `unknown` / `pending` / `uncertain`。不能为了减少 ID 数而强行合并。
5. 自动区优先级是“零错”，不是“覆盖尽量大”。`0 个自动决定` 是覆盖失败，不是准确率通过。
6. 不得把 test11 的人工反馈、track ID 常量或 owner review 写进推理逻辑。review 只能在推理完成后评分。
7. 不得把同一批开发 Gold 上事后挑出的阈值称为 unseen、LOO、production-ready 或 calibrated。
8. 不得把 GMM posterior 当成真实队别正确率；不得把 Wilson 下界当成号码识别正确率。
9. 不得把 `outlier` 直接叫“裁判”。当前合法名称是 `non_player_or_colour_model_outlier`。
10. 不得把 pairwise 直接命中数和传递闭包后的 identity 命中数混写；两者都要报告。
11. 所有正式产物必须新建版本目录；不得覆盖既有 `outputs/*-vN`。
12. 修改 checksum 绑定的代码/配置后，旧 manifest 失效是正常的；必须显式更新绑定并生成新版本，不能绕过校验。
13. 不得 `git reset --hard`、`git clean`、大范围 checkout/revert，也不得覆盖其他人的未提交改动。
14. 未经用户要求不要 commit；若用户批准 commit，先跑完整测试、`git diff --check`、Trellis validate，再按逻辑分批提交。
15. GPU 任务先确认真的使用 GPU；绝不允许 GPU 失败后静默退回 CPU 并声称成功。
16. 每轮都要明确报告：做了什么、用的哪份数据、是否看过 test10、错合并/错切数、自动覆盖率、还有什么没完成。

如果新结论与本文冲突，先找实际 report/manifest/source checksum；没有新证据时以本文和冻结 JSON 为准，
不要凭“常识”重写结论。

---

## 0.5. court 标定进展（2026-08-11 突破与固化，必读）

**历史结论已被推翻**：旧交接/早期 commit 说"KaliCalib 对 test9 逐帧 97% 错、仅手工标定可救"——
**已证伪**。经过 40+ 版实验，court 标定已达到自动可用、可复现、可单测的固化状态。

### 当前固化版本：v46（commit `e2c6f70`）

`courtstate/experiments/court_calib/anchor_flow_court.py` 是 court 标定单一真相。
算法（详见 `.trellis/tasks/08-08-court-anchor-flow/solidify-v46-spec.md`）：

1. **每帧 USAC_ACCURATE 拟合 H + 几何健全性门**（边长/面积/凸性/长宽比/对边比，
   相对 shot 早期参考的面积与长宽比范围）——修 test5 末段"假好锚收缩"。
2. **一致锚链生长**（质量最高 seed +3段冠军 seed，向两端长，相邻锚 ≤12px/帧且几何合法才纳入，
   拒坏锚不挖空）。
3. **无长 hold**：首尾锚之外用光流双向外推跟随镜头；锚间光流递推+两端锚 smoothstep 几何约束
   混合——修 test4 全场快扫"钉死等"。
4. 帧间封顶 20px + 连续段中值平滑（不跨 unavailable）；player mask 屏蔽光流特征；nonlive 段不产 H。

**h_source** ∈ `anchored|flowed|interpolated|held|unavailable`。**确定性**：`cv2.setRNGSeed`，
双跑逐字节一致。**fail-closed**：无锚→逐帧 unavailable，不编造 H。

### 关键 bug 修复：三分弧方向（commit `e2c6f70` 同批）

`courtstate/consumers/kali_court.py:draw_full_court` 原代码两个三分弧都用 `+x`，
导致**右半场三分弧画到场外/篮架方向**（所有右半场视角视频都中招）。
改为 `sign=-1`（右半场弧朝场内）。这是 owner 一开始就指出的"三分线跑篮架外面"的真实 bug，
非 H 精度问题。

### 验收状态（owner 目检："差强人意，勉强接受"）

- test5–9 + test3/4/11 共 8 场回归；45 单测本地+bb198 远端全绿；
  与 `/tmp/v46.py` 实验脚本逐字节一致（5 场完全相同）。
- 帧间 disp ≤20px，held 帧少，无闪无大跳，test5 不收缩，test4 全场转换跟得上。
- 全程 `test10_opened=false`、`advisory_only=true`、`gold_eligible=false`。

### 边界（诚实，接手者不要试图在算法层突破）

- 剩余的盲区/漂移是 **KaliCalib 关键点回归 ~25px 的物理上限**，不是算法能解决的。
  试过的密集光流（Farneback v47）反而更差——稀疏 LK +光流填充已是最优。
- **唯一实质突破**=将来有 CBA court 标注数据时，重训 court 检测器（`court_calib/07-14` 任务范畴，
  需数据，非本任务）。在那之前，court 标定到此为止。
- court 坐标作 **advisory**；盲区段（`h_source=unavailable`）不进 hard 约束（与 §7 Phase D 一致）。

### 复现命令

```bash
# bb198 远端（需 torch + KaliCalib 权重 + kali_assets）
ssh -o BatchMode=yes bb198 'cd /home/d0ng/basketball-sam && /home/d0ng/venv/bin/python \
  courtstate/experiments/court_calib/run_anchor_flow_court.py \
  --video /home/d0ng/basketball-artifacts/test9-input.mp4 \
  --output-dir /home/d0ng/basketball-artifacts/anchor-flow-test9-v46 \
  --max-frames 300 \
  --model /home/d0ng/kalic/2022-winners-camera-calibration-challenge/models/model_test.pth \
  --kali-root /home/d0ng/kali_assets \
  --shots /home/d0ng/basketball-artifacts/production-chain-test9-20260804-202953/shots.jsonl \
  --detections /home/d0ng/basketball-artifacts/production-chain-test9-20260804-202953/detections/detections.jsonl'
# 本地纯函数单测（无需 GPU）
.venv/bin/python -m pytest courtstate/experiments/court_calib/test_anchor_flow_court.py -q
```

### 已知未做（归后续任务，非本交接范围）

- 接入 `court_project_tracklets.py` 作为每 shot 逐帧 H 估计器（opt-in，新任务）。
- 接 `join_court_coordinates.py` 产 tracklets_court.jsonl（joiner 已写好，换 H 来源即可）。
- court 坐标作 advisory 接入 role 拒识 / 全局身份图（回 §7 Phase D）。

---

## 1. 一句话目标、当前真实状态、最近正确方向

### 1.1 最终目标

输入一场陌生 CBA 广播录像，输出：

- 所有场上球员的连续内部身份轨迹；
- 能可靠读号时的队别 + 号码/姓名；
- 不能命名时仍保留连续 anonymous identity；
- 每帧球员的场上坐标；
- 自动区、人工队列、pending/unknown 清楚分层；
- 最终以错合并、错切、覆盖率和人工纠错时长验收。

### 1.2 当前真实完成度

已经完成并有可复现证据：

- 7 场开发 Gold 的轨迹纯度基准；
- 真实跨 raw-track owner 单审开发 Gold；
- 当前零错但低覆盖的 connector 基线；
- GTA 官方 connector/splitter 的隔离复现及负结果；
- 全 7 场 exact-frame multi-cue splitter 扫描；
- test11 强号码锚定候选：只自动锁 t27 为 `A#22`，其余保守 pending；
- test11 逐 observation team posterior + reject option；
- 全测试 497 passed，三类最新正式候选均连续 3 次 byte-for-byte 一致。

尚未完成，不能宣称已经解决：

- game-disjoint 的真实号码 Gold 与命名准确率校准；
- game-disjoint 的真实 team/role Gold；
- 自动识别裁判/工作人员；
- 自动 splitter 晋升；
- 全局约束 identity graph；
- 全管线 observation/named/court coverage 与纠错时长验收；
- test10 首考。

### 1.3 继续方向

**不要再回到“学一个通用外观 embedding 然后直接塞回追踪器”。** 已有 7 连实验和 GTA 迁移都说明，
现数据规模下这条路线会增加错合并。正确方向是：

```text
纯运动短轨
  -> 保守切分（先保证每个原子纯）
  -> 每个原子提取独立证据（手工 LR / GTA 距离 / number / team / role / court）
  -> hard conflict 先否决
  -> deterministic 全局一对一连接
  -> strong number 只给纯且稳定的内部身份命名
  -> 其余保留 anonymous / pending
  -> 最后附加 court 坐标并统计纠错时长
```

---

## 2. 接手后前 15 分钟：只做这些，不要先改算法

```bash
cd /Users/zhangwendong/basketball-sam

# 1) 确认当前任务与工作树，不要清理
python3 ./.trellis/scripts/task.py current --source
git branch --show-current
git rev-parse HEAD
git status --short

# 2) 阅读当前任务与本交接
sed -n '1,240p' SESSION_HANDOFF.md
sed -n '1,240p' .trellis/tasks/08-06-automatic-identity-coverage/prd.md
sed -n '1,280p' .trellis/tasks/08-06-automatic-identity-coverage/design.md
sed -n '1,320p' .trellis/tasks/08-06-automatic-identity-coverage/implement.md

# 3) 只验证现状；不打开 test10
.venv/bin/python -m pytest -q courtstate
git diff --check
python3 ./.trellis/scripts/task.py validate 08-06-automatic-identity-coverage
```

预期基线：

- branch: `feat/rfdetr-bytetrack`
- handoff 时 HEAD: `275acc39cd258df386cba98ae511673a72fba447`
- 工作区已有 43 个 modified/untracked 路径；这是正常状态，不能清掉。
- 测试：`497 passed`，可见 8 个既有 PyTorch warning。
- 当前 Trellis task：`.trellis/tasks/08-06-automatic-identity-coverage/`，状态 `in_progress`。

若实际状态变化：先记录差异，不要立刻回滚。只有测试失败且能定位到本轮修改时才修本轮问题。

---

## 3. 数据、Gold、暴露边界

### 3.1 7 场开发 Gold（test3–test9）

| 项目 | 数量 | 能证明什么 | 不能证明什么 |
|---|---:|---|---|
| 游戏 | 7 | 可以做 leave-one-game-out | 不是陌生 test10 |
| Gold components | 137 | raw track 内纯度/切分 | 旧 Gold 本身不跨 raw track |
| 总 observations | 7896 | 全量 splitter 输入 | 其中并非全部已分配到 Gold |
| 已分配 observations | 6607 | Gold component 覆盖 | 其余必须 unknown |
| raw tracks | 144 | 全相邻边界扫描 | 不等于真实球员数 |
| eligible adjacent boundaries | 7270 | splitter 评估分母 | 不等于跨轨连接 Gold |

### 3.2 temporal ledger

- 总计 101 pair。
- clean 94 pair：`same_identity=44`，`different_identity=50`。
- questionable held 7 pair：只能做诊断，不能参与拟合或主指标分母。
- 这些 temporal pair 都是同 raw-track 边界，不能冒充真实跨轨 connector Gold。

### 3.3 真实 cross-track owner Gold

- owner blind review + consistency recheck 后：`same=26`，`different=100`。
- `uncertain=10` + `unresolved conflict=2` 排除在主评分外。
- `internal conflict=0`。
- 标签等级：`owner_single_review`。
- 用户已同意开发阶段一个人审核即可，但不能称为 independent dual review。

权威报告：

- `outputs/cross-track-connector-baselines-v1/connector_baseline_evaluation.json`
- `outputs/gta-official-connector-benchmark-v1/gta_connector_evaluation.json`

### 3.4 test11

- 这是已看过的人为已知失败 smoke，不是 unseen。
- 34 个 raw tracklet，2240 observations。
- 用户目检事实：
  - t27 始终为白衣 22，可靠；
  - t2 发生串人，前段主要是 2 号，后段很多是 22；
  - t17 是裁判并与多人纠缠；
  - t18 视频不清晰，不能强判 22；
  - 之前一段上方候选有穿人、下方不是 22。
- 这些事实只用于 test11 smoke 评分和错误分析，不能被算法作为 track ID 特例读取。

### 3.5 test10

`test10` 仍完全封存。当前所有正式 manifest 都应写：

```json
{
  "test10_opened": false,
  "unseen_claim": false,
  "production_promotion_allowed": false
}
```

真正首考前必须再次向用户请求明确批准；批准前连路径枚举都不要做。

---

## 4. 当前已验证结果：不要丢失结论，也不要过度解读

### 4.1 Connector

#### 当前推荐的保守开发基线

`frozen_proxy_plus_team_reject`：

- 26 个 same pair 中直接/闭包连接 6 个；
- 100 个 different pair 中 wrong merge = 0；
- wrong split = 20；
- 当前 scope 内零错但覆盖很低。

这只是 connector 子范围，不代表完整视频全员轨迹已经零错。

#### post-Gold cross-cue union 候选

- direct same 命中 8/26；
- equivalence closure 连接 9/26；
- 当前 Gold 上 wrong merge = 0；
- wrong split = 17；
- 这是看过当前 Gold 后挑出的 `development_candidate_cross_cue_union`，不能称为预冻结 unseen 结果。

#### GTA 官方 connector

- 官方 SportsMOT 阈值 0.4 在 CBA 上：100 个 different 中 77 个 wrong merge；
- 传递闭包后造成 85 个 hard-negative constraint violation；
- 禁止把 0.4 复制进 CBA production。
- 同开发 Gold 事后 oracle 仅 direct 3/26、closure 4/26，虽零错但覆盖更差且是同数据 oracle。

### 4.2 Splitter

#### GTA 官方 splitter

- 默认在 137 个纯 Gold component 中切碎 36 个，影响 2084 observations。
- LOO 严格门仍在 test6 切碎 1 个 component / 12 observations。
- 结论：仅 advisory，不能自动执行。

#### exact-frame multi-cue

权威目录：`outputs/multicue-change-point-benchmark-v5/`

- 7896 observations、144 raw tracks、7270 adjacent boundaries；
- 实际消费并校验 895 个 unique source frames；
- pose：7855/7896 有效，其中 full=7606、small fallback=249、missing=41；
- 通用 grid LOO：3 wrong cut / 1 true cut；
- 双颜色门：0 wrong / 1 true，但固定 torso 色与 pose torso 色高度相关，独立证据门失败；
- 独立 OSNet anchor + 双颜色：1 wrong / 1 true，仍不合格；
- 全开发集事后 strict 参数 `.25/.4/.5`：0 wrong / 2 true；仅冻结为下一份真正 unseen 候选，不能叫 LOO。
- `automatic_split_allowed=false`。

### 4.3 Strong number（test11）

权威目录：`outputs/strong-number-anchor-test11-v3/`

当前 policy（配置文件才是最终真值）：

- subject-safe crop；
- `min_box_height=120`；
- `min_back_score_fraction=0.1`；
- `min_full_reads=3`；
- `min_agreement_fraction=0.8`；
- `min_frame_span=16`；
- 8 帧一个 temporal bucket，至少 2 个 bucket；
- Wilson repeated-read agreement lower bound 至少 0.7；
- 不允许第二个质量合格的完整号码；
- 必须在对应队 roster 内。

结果：

- raw reads 564，subject-safe 316；
- 只自动锁 t27 -> `A#22`；
- t27：`22 x 12`，frame span 24，3 个 temporal buckets，Wilson LB 0.757499；
- 自动覆盖 1/34 tracklet、70/2240 observation = 3.125%；
- 33/34 tracklet pending；
- t2：没有质量合格完整号码且 team A/B 混合，pending；
- t18：只有一次 22，span=0，Wilson LB=0.206543，pending；
- t17：21x5 + 11x1，存在完整号码冲突、LB=0.436491、21 不在 A roster，pending。

重要：Wilson 下界只衡量“重复 OCR 是否一致”，没有 named Gold 时不能解释成“身份正确概率”。

### 4.4 Team posterior + reject option（test11）

权威目录：`outputs/team-posterior-test11-v1/`

- 固定 torso HSV/Lab feature；
- isolated observations 上 RobustScaler；
- two-component diagonal GMM，`random_state=0`；
- outlier 阈值为 calibration log-likelihood 的下 5%；
- observation max posterior < 0.9 才 team unknown；
- t27 强号码锚只把对应 component 定向为 A；另一 component 推断为 B，manifest 显式记录 `single_anchor_complement_inference=true`；
- 无锚时 unit test 保证 `cluster_only + team=unknown`；
- 不做 track-majority 反写覆盖每帧。

结果：

- 2240 obs，2240 feature rows，251 source frames；
- 2090 accepted，150 outlier；
- track summary：16 accepted，11 outlier，4 suspected transition，3 team_unknown；
- t2：A=90、B=73、outlier=7；0–93 主要 A，103–208 主要 B，正确保留 transition；
- t17：A=4、outlier=8，outlier fraction=0.667；只证明进入 reject option，不能证明“模型识别为裁判”；
- t18：A=69、B=5、outlier=9，较稳定 A；号码仍不足；
- t27：A=70/70，稳定。

重要：本次没有 posterior-unknown observation，说明 GMM 可能非常“自信”；这不是模型可靠的证据，反而说明必须用真实 team/role Gold 校准。

---

## 5. 权威文件索引与 SHA256

### 5.1 Multi-cue splitter

| 文件 | SHA256 |
|---|---|
| `outputs/multicue-change-point-benchmark-v5/evaluation_report.json` | `f9475f2ed591c0160d51d8f3e7b2bb61f83b596960524c63f8cdd1eb0517f527` |
| `outputs/multicue-change-point-benchmark-v5/manifest.json` | `f6fda77bf81c674342145a0992ab94a1e21469103bc1a50146609eba62c95b71` |
| `.../evaluate_multicue_change_point_candidate.py` | `2563c9d61f3438b3fb71dfc6231030f98e97d346b607e215635b73ba04522990` |
| `.../multicue_change_point_benchmark_config.json` | `b875c4d318ebbb6e8c7cf64679fe9c42dd593e49482eb24f72f6e5e8d3d4c7eb` |

完整 source frames：`outputs/gta-official-splitter-source-frames-v1/`，约 372 MB。
Pose：`outputs/multicue-pose-v1/`，约 6.4 MB。
OSNet feature cache：`outputs/gta-official-splitter-feature-cache-v2/`。
Pose 模型 `yolov8m-pose.pt` SHA256：
`dbe539ea268db2534390942cfdf206e521f376f19e5415967a57f6a2ddfa3c90`。

### 5.2 Strong number

| 文件 | SHA256 |
|---|---|
| `outputs/strong-number-anchor-test11-v3/evaluation_report.json` | `749b6454fcc1cccb641780bbda1715fc161dd8567905e2f43de433cd3d2deb31` |
| `outputs/strong-number-anchor-test11-v3/manifest.json` | `e65192e34a0493f98f68bce64c8de59e6a412217cc65b1a9230f00c7985742f5` |
| `.../number_anchor_pipeline.py` | `9d717c4c3f8f7bc02c141e47ed12d88dc10562556ea5883b6ecb6e60de7998dc` |
| `.../strong_number_anchor_test11_config.json` | `e5aa0c635fa5274e908b465f3c2b07fc44b01b44a356415c145040ba2ad4a598` |
| `.../evaluate_strong_number_anchor_candidate.py` | `108f7aea8df5c34bf82edadc3b90b3efbd9872be5744eeb972326ff3eb281cbc` |

### 5.3 Team posterior

| 文件 | SHA256 |
|---|---|
| `outputs/team-posterior-test11-v1/evaluation_report.json` | `d1aa94b267db0e73b2f21bae4f8daa29debf4912be88fe7490fc78296a1cd12a` |
| `outputs/team-posterior-test11-v1/manifest.json` | `dd82c5d89e0a22c4c1ab58c238bbf1a12890424dd3b3f512061098284b8934bf` |
| `outputs/team-posterior-test11-v1/team_features.jsonl` | `ea6d0951a3ac85192d72faf62d57859f5e323656c83a99263aa0962806d97375` |
| `outputs/team-posterior-test11-v1/team_posteriors.jsonl` | `120113d0e3821b9e5b3d5435aa6d99ebdbc7fa0c0901414419f37c9fdcea44b2` |
| `.../team_posterior.py` | `6679950af2921f5c17b94505594f9e4b485004dc480c5e0ea5dfa3d539931ad9` |
| `.../team_posterior_test11_config.json` | `10788700ccfe7e45dd6fd679f01727481d49c938fbc6b9bd87cbec7fd91d31a1` |
| `.../evaluate_team_posterior_candidate.py` | `1f35b6488cd62e04d8474d8bc80638454d46eafc704999b9a5d3c8c453e7f4d3` |

上述 `.../` 均指：
`courtstate/experiments/hota_eval/track_atoms/`。

### 5.4 Trellis research

按顺序读：

1. `.trellis/tasks/08-06-automatic-identity-coverage/research/2026-08-06-benchmark-schema-inventory.md`
2. `.../2026-08-06-external-method-reassessment.md`
3. `.../2026-08-06-test11-automation-audit.md`
4. `.../2026-08-07-multicue-splitter-benchmark.md`
5. `.../2026-08-07-strong-number-test11.md`
6. `.../2026-08-07-team-posterior-test11.md`

---

## 6. 精确复现命令（默认配置；新目录；禁止覆盖）

### 6.1 Strong number test11

```bash
cd /Users/zhangwendong/basketball-sam
out=outputs/strong-number-anchor-test11-v4
test ! -e "$out" || { echo "输出已存在，换新版本名"; exit 1; }
.venv/bin/python \
  courtstate/experiments/hota_eval/track_atoms/evaluate_strong_number_anchor_candidate.py \
  --output "$out"
```

### 6.2 Team posterior test11

```bash
cd /Users/zhangwendong/basketball-sam
out=outputs/team-posterior-test11-v2
test ! -e "$out" || { echo "输出已存在，换新版本名"; exit 1; }
.venv/bin/python \
  courtstate/experiments/hota_eval/track_atoms/evaluate_team_posterior_candidate.py \
  --output "$out"
```

### 6.3 Multi-cue 7 场复现

```bash
cd /Users/zhangwendong/basketball-sam
out=outputs/multicue-change-point-benchmark-v6
test ! -e "$out" || { echo "输出已存在，换新版本名"; exit 1; }
.venv/bin/python \
  courtstate/experiments/hota_eval/track_atoms/evaluate_multicue_change_point_candidate.py \
  --feature-cache outputs/gta-official-splitter-feature-cache-v2 \
  --source-frames outputs/gta-official-splitter-source-frames-v1 \
  --output "$out"
```

### 6.4 确认 byte-for-byte 可复现

不要重用同一个输出目录。创建 `-replay-a`、`-replay-b` 两份，然后：

```bash
find outputs/候选目录-a -type f -print0 | sort -z | xargs -0 shasum -a 256 > /tmp/a.sha
find outputs/候选目录-b -type f -print0 | sort -z | xargs -0 shasum -a 256 > /tmp/b.sha

# 路径前缀不同会导致整行不同；只比较 hash 和相对文件名，或逐个 cmp。
diff -ru outputs/候选目录-a outputs/候选目录-b
```

如果 report 内写入绝对 output path 或时间戳，先判断 schema 是否本来就要求稳定；不能简单删除可追溯字段来“制造一致”。

### 6.5 修改后的最小验证

```bash
.venv/bin/python -m pytest -q \
  courtstate/experiments/hota_eval/track_atoms/test_strong_number_anchor_candidate.py \
  courtstate/experiments/hota_eval/track_atoms/test_team_posterior.py \
  courtstate/experiments/hota_eval/track_atoms/test_multicue_change_point_candidate.py

.venv/bin/python -m pytest -q courtstate
git diff --check
python3 ./.trellis/scripts/task.py validate 08-06-automatic-identity-coverage
```

---

## 7. 下一阶段实现顺序（严格按顺序，不要一次大改）

### Phase A：先补 role/team/number 的真实开发 Gold

这是当前最大瓶颈。没有这些 Gold，继续调 posterior/阈值只能得到看起来漂亮但不可验证的数。

#### A1. Role evidence 与 role Gold

目标不是先做复杂神经网络，而是先让非球员无法进入身份自动区。

建议新增文件（名称可微调，但职责不要混）：

- `build_role_review_package.py`：只生成盲审素材和 checksum manifest；
- `role_evidence.py`：纯函数提取/融合证据；
- `evaluate_role_reject_candidate.py`：game-disjoint 评估；
- `role_reject_benchmark_config.json`；
- `test_role_evidence.py`。

每个 observation/segment 至少保留：

- detector class 与 detector confidence（仅在来源可靠时使用）；
- bbox 高度/宽高比/截断/边界接触；
- pose 是否存在、肩/胯关键点质量；
- fixed torso 和 pose-guided torso/shorts 颜色；
- GMM log-likelihood/outlier 状态；
- number full/partial/unreadable 和 roster conflict；
- team posterior/stability/transition；
- 同帧球员数量、同时出现约束；
- source frame、bbox、模型/代码/config SHA。

首版输出只允许三态：

```text
player_candidate        # 有正证据，但不等于命名
non_player_candidate    # 只用于 reject，不自动给具体职业
unknown                 # 缺证据或冲突
```

禁止规则：

- 不得写“黑衣服 = 裁判”；客队、教练、场边人员、灯光都会破坏该规则。
- outlier 只能作为拒绝证据，不能单独当 role label。
- 不能因 OCR 不在 roster 就断言裁判；也可能是 OCR 错、队别错或串人。

盲审包抽样要覆盖：7 个开发游戏、accepted/outlier/transition/number-conflict、大小框、背面/正面、遮挡、场边、裁判/球员/工作人员。
推理产生候选之后，owner 看不到模型预测地打标签。允许 owner 单审作为 development Gold，但 manifest 必须写 `owner_single_review`。

晋升门：

- game-disjoint；
- non-player 被晋升为 player/named identity = 0；
- uncertain/missing 一律 abstain；
- 报告每角色和每游戏 coverage，不能只报总准确率。

#### A2. Named-number Gold 与校准

现 7 场 Gold 没有 jersey/player label，所以当前号码阈值不能称为 game-disjoint calibrated。

建立 blind subject-safe strip review：

- 一个 review item 对应一个明确 subject 的时间片/track atom；
- 原图、bbox、时间戳、裁剪来源全部 checksum 绑定；
- owner 标签字段建议：`same_subject`、`role`、`team_if_visible`、`full_number`、`partial_digits`、`unreadable`、`contaminated_by_other_person`、`uncertain`；
- Gold 不能从 OCR 读数或 roster 自动回填；roster 只在推理时做合法性约束；
- 抽样必须包含 1–2 张错人、纠缠、错误框、正面无号、只见一位数字、反光和低分辨率。

聚合规则：

1. 先做 subject safety；不安全 crop 不投票。
2. 再做质量门；低框高、背部质量差、严重截断只保留诊断，不投 full vote。
3. 同一短 burst 不能靠大量近重复帧淹没其他时间；按固定 temporal bucket 计独立支持。
4. 任意第二个质量合格完整号码出现，默认 `pending`，不得用多数票硬压过去。
5. 如果错人 crop 恰好读出与目标相同号码，number 通道自身无法发现；必须依赖 purity/team/role/同时出现约束阻断。
6. 单个完整读号不能自动锁；partial 只能作软支持，不能完成命名。
7. roster 缺失时不得自动命名；对应输出 `roster_unavailable`。

对用户问过的“其中一两张照片不是这个球员怎么办”的明确答案：

- 若错图被 subject-safety 识别出来：直接拒绝该图；
- 若错图读出不同完整号码：整个 anchor 进入 pending；
- 若错图无号/模糊：它不增加支持；
- 若错图恰好同号：号码无法单独识别，必须靠轨迹纯度、队别、角色和同帧冲突；
- 绝不让人工在推理前手挑“看起来对的图”，否则评估泄漏。

按游戏 LOO 选阈值。必须单独报告：full-number precision、named identity precision、tracklet coverage、observation coverage、conflict abstention、roster-unavailable coverage。

#### A3. Team posterior 的跨游戏评估

把 test11 候选推广到 7 场开发数据，但先不要自动给 A/B 语义：

- 无号码/人工 team anchor：输出 `cluster_0/cluster_1`，语义 team=unknown；
- 单一可靠 anchor：可以显式做 complement inference，但要单列风险；
- 两个互相冲突的 strong anchor：整场 orientation 进入 conflict，不得硬选一个；
- observation-level posterior/outlier 必须保留，不能 track-majority 反写；
- 照明/镜头切换明显时考虑按 shot 拟合或加 shot normalization，但必须用跨游戏 Gold 验证；
- GMM posterior 需要用真实 team label 做温度/距离校准，或至少用 reliability curve 证明；不能因为数值接近 1 就信。

晋升门：opposite-team false accept = 0，role/non-player promotion = 0；并报告无 anchor、单 anchor、双 anchor三组结果。

### Phase B：把保守证据接进 splitter

不要直接把 test11 t2 的 93–103 写成常量。它只是一个已知 smoke。

下一 unseen 候选先冻结已得到的 strict `.25/.4/.5` 参数，不在 7 场同 Gold 上继续调。

新增候选边界证据：

- 两侧都分别有 strong full number，且号码冲突；
- 两侧稳定 team posterior 不同，中间有 unknown/outlier guard band；
- role/player 状态改变；
- OSNet appearance change；
- fixed torso 与 pose torso（注意两者相关，不能虚报成两路独立证据）；
- motion/box discontinuity、frame gap、occlusion；
- 有可靠 homography 时的 court continuity，但 court missing 不能当负证据。

自动 cut 的建议逻辑不是简单 OR，而是：

```text
hard conflict（可靠 full-number 冲突 / 同时出现矛盾）
OR
appearance change + 至少一个真正独立的辅助证据
```

输出要求：

- observation 数量绝对守恒；
- 每个 observation 只属于一个 segment 或明确 unknown transition；
- guard band 内不硬分给任一边；
- 同一 Gold component 的 wrong cut = 0；
- component fragmentation = 0；
- 0 cut 不能只写“零错”，必须同时写 true-cut coverage=0。

test11 预期 smoke：

- t2：应被标记 suspected transition，未来 Gold 允许后才自动切；
- t27：不切；
- t17：优先 role reject，不因 outlier 随意切成多个“球员”；
- t18：号码不足，不按 22 自动切/锁。

### Phase C：实现 constrained global identity graph

只有 A/B 的 Gold 门基本通过后再做。不要先写一个贪心 union-find 然后逐轨挂号码锚。

#### 节点

- 纯 `track atom` / segment；
- 带 game/shot/time/raw_track/segment 范围；
- 保留 observation 列表和所有证据 provenance；
- node 可以是 anonymous，不要求号码。

#### Hard constraints（任何一条成立都不能连接）

1. 同帧两个空间分离的人；
2. 时间重叠且不是经过确认的 duplicate detection；
3. 已校准且稳定的 opposite team；
4. 两侧 strong full-number 冲突；
5. 任一侧 non-player/reject；
6. 号码不在对应 roster；
7. shot/court 物理不可能跳跃（仅 court 可靠时启用）。

对于同帧高度重叠的 duplicate box，允许专门的 duplicate waiver，但必须用 IoU/关键点/检测来源定义；不能把所有时间重叠都豁免。

#### Soft edges

- 已验证的手工特征 LR（鞋/脸/双膝/臂等）；
- GTA SportsMOT OSNet distance，只作候选信号，不能用官方 0.4；
- 时间间隔、运动连续性、shot boundary；
- team same/unknown；
- partial number；
- 有效 court continuity。

#### 求解器

- deterministic maximum-weight matching、min-cost flow、ILP 或等价全局约束方法；
- 不允许处理顺序改变结果；
- 不允许不可逆的逐轨 union；
- 新证据到来后全局重算，输出 assignment change；
- 同一时间每个 identity 最多一个有效 player observation（duplicate waiver 除外）；
- identity 内部可以完全匿名；命名是之后的独立层。

#### 输出 schema 最少字段

```json
{
  "identity_id": "anon_game_shot_0007",
  "name_status": "anonymous|named|pending",
  "team": "A|B|unknown",
  "jersey_number": null,
  "segments": [],
  "decision_tier": "auto|manual|pending",
  "hard_constraints_checked": [],
  "soft_edge_score": null,
  "provenance": {},
  "assignment_revision": 0
}
```

#### 评估必须分开

- direct pair metrics；
- equivalence closure metrics；
- identity collision；
- wrong merge / wrong split；
- anonymous continuity coverage；
- named tracklet/observation coverage；
- pending/人工比例；
- assignment correction count 与纠错时长。

### Phase D：Court 坐标

身份图稳定后再附坐标；不要把 homography 缺失当“不是同一个人”。

- anonymous identity 也可拥有 court trajectory；
- homography confidence、可见区域、脚点来源必须留 provenance；
- court missing = unknown，不是 negative evidence；
- 坏 homography 自动关掉 court hard constraint；
- 必须报告 `without_court` / `with_court` 同折消融；
- 相机切换、回放、近景、篮下遮挡分别统计。

---

## 8. 多场景决策矩阵（后继模型照表实现/测试）

| 场景 | 自动系统正确行为 | 禁止行为 | 需要记录 |
|---|---|---|---|
| 同一球员连续可见 | 保持同 atom/identity | 因单帧颜色波动切开 | motion/appearance/quality |
| 短遮挡后重现 | 软连接，hard constraint 全过才合并 | 只因位置近就合并 | gap、预测位置、second-best margin |
| 长时间离场再上场 | anonymous 候选连接；有强号再命名 | 假设离场前后一定同人 | 时间、roster、number、team |
| raw track 内同队串人 | 出现独立 appearance/number conflict 才切；否则 pending | team 相同就不切 | 边界两侧窗口证据 |
| raw track 内跨队串人 | 稳定 team transition + appearance change 可候选切 | 用单帧 team flip 切 | posterior runs、guard band |
| 两球员纠缠/穿人 | subject-unsafe crop 拒绝，边界 pending | 将混合 crop 用于号码锁定 | 人数/pose/overlap |
| duplicate overlapping boxes | 专门 duplicate 判定后去重/waiver | 当成两个身份 hard conflict 或随意合并 | IoU、pose、detector provenance |
| 同帧空间分离两人 | hard different | 任何传递闭包把二者合并 | frame、距离、closure violation |
| 两队有相同号码 | team+number 组成身份；不能跨队合并 | 只用号码连接 | team calibration/roster |
| 同队出现相同号码 | 默认 conflict/pending，检查 OCR/roster/串人 | 强行选一个 | roster version、reads |
| 单次完整读号 | pending | 自动锁号 | quality、span、bucket |
| 多次同号但都在同一 burst | 独立性不足，pending | 把近重复帧当多票 | temporal bucket |
| 多次同号跨时间桶 | 通过其他门后可 strong | 跳过 purity/team/role | Wilson、span、roster |
| 出现第二个完整号码 | 整个 anchor pending | 多数票硬压冲突 | conflict reads及帧 |
| 一两张照片是错人 | subject-unsafe 剔除；若不同 full number 则 pending | 人工先挑图后再称自动 | contamination 原因 |
| 错人但恰好同号码 | 号码通道不作判断，依赖 purity/team/overlap | 声称号码一致所以安全 | 其他独立证据 |
| 只有 partial digit | 作软证据或 pending | 当 full number 命名 | partial candidates |
| 正面/侧面看不到背号 | unreadable/pending | OCR 幻觉式填号 | orientation/back score |
| 低分辨率/小框 | 质量拒绝 | 降低阈值求覆盖 | bbox height、source |
| pose 缺失 | 保留 missing；走其他证据或 pending | 用 0 填成“相似” | missing reason |
| team 无 anchor | cluster only，A/B 语义 unknown | 自行给 cluster 贴主客队 | orientation status |
| team 单可靠 anchor | 可定向一簇，互补推断显式标注 | 把互补当独立真值 | anchor provenance |
| 两个强 anchor 冲突 | 全场/shot orientation conflict | 选置信度略高者硬定向 | conflict set |
| 裁判/工作人员 | role reject 或 unknown | 当球员命名/入 roster | role evidence/outlier |
| 球衣接近裁判颜色 | 多证据，必要时 unknown | 黑色硬规则 | pose/shorts/roster |
| 灯光/白平衡变化 | shot normalization 或 unknown | 全场一个颜色中心强制覆盖 | shot/camera metadata |
| 转播镜头切换 | 新 shot，不跨镜头强接，除非证据足 | 用 motion 跨 cut | shot id/frame gap |
| 慢动作/回放 | 标记 replay/shot 或隔离 | 与实时轨迹并入 | source timeline |
| 替补/板凳/场边 | role/on-court uncertain；不进场上 identity | 看到队服就算场上 | court zone/role |
| detector 漏帧 | gap，允许匿名续接 | 插值后冒充检测真值 | observed/interpolated flag |
| court 标定缺失 | 不使用 court 约束 | missing 当不连续 | calibration status |
| court 标定明显错误 | 自动禁用并报警 | 继续作为 hard conflict | reprojection/error gate |
| 完全没有自动决定 | 报 coverage=0、gate 未过 | 只报 wrong=0 宣称成功 | numerator/denominator |
| test10 名称/路径出现 | 立即停止，向用户请求批准 | 顺手打开/列目录 | `test10_opened=false` |

每个场景至少写一个 unit test 或 fixture；包含缺失值、冲突值和顺序打乱后的 determinism 测试。

---

## 9. 指标定义与报告模板（避免“看起来不错”）

### 9.1 必报指标

```text
wrong_merge                不同真实身份被自动并为同 identity
wrong_split                同一真实身份未被连接/被拆散
wrong_cut                  同一纯 Gold component 内发生自动切分
true_cut                   已知串人边界被正确切出
collision                  同一 identity 同帧出现两个空间分离实例
unknown_promotion          unknown 被无证据晋升
non_player_promotion       裁判/工作人员被晋升成球员身份
tracklet_coverage          自动处理 tracklet / 总 tracklet
observation_coverage       自动处理 observation / 总 observation
anonymous_continuity       只连续但未命名的覆盖
named_coverage             有队+号/姓名的覆盖
pending/manual fraction    仍需人工比例
correction_count/latency   人工纠错次数与耗时
```

### 9.2 分母纪律

- unknown/uncertain 不从总覆盖分母偷删；
- held/questionable 不进入主准确率，但必须单列数量；
- 0 wrong 且 0 predicted positive 时，precision 不可写 100%，应写 null/undefined，并报告 coverage=0；
- 每游戏、每角色、每证据可用性分层；
- direct 与 closure 分开；
- test11 已知 smoke 和 7 场 LOO 分开；
- same-data oracle 单独放“上限诊断”，绝不放主结果。

### 9.3 自动晋升硬门

在开发阶段，至少同时满足：

- wrong merge = 0；
- wrong cut = 0；
- non-player promotion = 0；
- unknown promotion = 0；
- collision = 0；
- observation conservation；
- game-disjoint；
- 有非零 coverage；
- 三次确定性复现；
- 输入/代码/配置/输出 checksum 完整；
- `test10_opened=false`。

达不到就保持 `production_promotion_allowed=false`，不以“感觉更好”替代。

---

## 10. 代码修改原则与建议模块边界

### 10.1 保持纯函数与 I/O 分层

- feature extraction：只读输入，输出逐 observation feature；
- evidence aggregation：纯函数，缺失/冲突显式；
- graph construction：生成候选 edge 与 hard constraint；
- solver：给定 nodes/edges 得到确定性解；
- evaluator：推理先完成，之后才打开 review fixture；
- manifest writer：统一 checksum、schema、promotion flags。

不要把 test11 路径、owner review、阈值搜索和推理写在同一函数里。

### 10.2 每个新证据的最小合同

```text
value
status = observed|missing|rejected|conflict
confidence_kind
source_path/source_frame/bbox
model_sha256/code_sha256/config_sha256
reason codes
```

`missing` 不能悄悄变成 0；0 可能是合法数值。

### 10.3 确定性

- 所有集合迭代显式排序；
- 随机模型固定 random seed；
- JSON key 排序、稳定浮点格式、稳定 JSONL 行序；
- 输入文件列表排序；
- 输出不能含无必要的当前时间、临时路径或随机 UUID；
- graph tie 使用稳定 node/edge key 破局。

### 10.4 防泄漏

- split 必须按 game，不按 frame/crop 随机拆；
- 同 identity、同 raw track、近邻帧不能跨 train/test；
- owner review fixture 在推理完成后才读取；
- 不能从文件名/track ID 推断标签；
- 同一 Gold 上搜索出的候选必须标 post-Gold development。

---

## 11. 常见失败与恢复流程

### 11.1 checksum mismatch

1. 停止，不要加 `--ignore-checksum`。
2. `sha256sum` 对比 manifest 声称的输入。
3. 判断是代码确实修改、输入被覆盖、还是路径指错。
4. 若是有意修改：更新 config binding，使用新 output 版本，报告不可与旧版直接声称同输入比较。
5. 若输入意外改变：从冻结 artifact 恢复到新目录；不覆盖旧证据。

### 11.2 输出目录已存在

立即换 `vN+1`。不要 `rm -rf` 正式目录，不要在旧 manifest 上续写。

### 11.3 测试失败

- 先跑最小相关 test；
- 再跑 full `courtstate`；
- 只修本轮引入问题；
- 不为通过测试改 Gold/放宽断言；
- 如果是既有 warning，不把 warning 当 failure，但在交接中保留数量。

### 11.4 GPU/远端失败

远端别名：`bb198`，已知 RTX 3060 Ti；artifact 根目录 `/home/d0ng/basketball-artifacts`。

```bash
ssh -o BatchMode=yes bb198 'hostname; nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader'
```

- 先看 `nvidia-smi`；
- 日志要出现 CUDA device；
- 任务结束检查进程退出码、产物数量、manifest/checksum；
- 网络断开后先检查 durable artifact，不要直接重跑覆盖；
- 禁止静默 CPU fallback；
- 不在文档或命令输出中记录密码/token。

### 11.5 指标突然大幅变好

优先怀疑：

- Gold 泄漏；
- 分母变了；
- unknown 被排除；
- direct/closure 混了；
- 同数据 oracle 被当 LOO；
- review fixture 在推理前被读；
- track-majority 覆盖逐帧错误；
- test11 特例进入代码。

### 11.6 没有足够证据继续

正确动作是输出明确 `blocked by missing Gold`，并生成最小盲审包给用户；不是降低门槛或猜标签。

---

## 12. 用户人工协助应该如何设计

人工是辅助，不是主系统。目标是让用户只做最少、信息量最高的复核。

优先让用户审核：

1. 对自动晋升阈值最敏感的冲突样本；
2. role outlier（裁判/工作人员/球员）；
3. full-number 冲突或 subject contamination；
4. suspected transition 边界左右短视频；
5. graph 中 best/second margin 很小的连接。

展示形式：

- 视频优先于稀疏图片判断串人；
- 左右各一条时间连续 strip/短视频；
- 明确问一个二/三选一问题；
- 不显示模型建议标签，避免 confirmation bias；
- 原始导出 byte-for-byte 保存并写 checksum；
- `same` / `different` / `uncertain`，不能逼用户二选一；
- 一个人审核可以作为 development Gold，但报告写清 owner single review。

不要让用户做：逐帧全量修轨、先替模型挑干净图、为追求覆盖补猜号码。人工时间必须单独计入最终验收。

---

## 13. 下一位模型的具体首个任务（推荐）

**先做 Role/Number Gold review package，不要先做全局图。**

推荐拆成两个小 PR/工作批次：

### 批次 1：审计与设计，不改变 production

1. 读第 7 节 Phase A。
2. 盘点 7 场哪些 observation 有 source frame、bbox、pose、team feature、number crop。
3. 写 schema + sampling plan 到 Trellis research。
4. 写 unit tests，覆盖 missing/conflict/contamination。
5. 生成一个很小的 dry-run review package，只用于核验格式，不先让用户标大批量。
6. 报告每场能覆盖多少、缺什么、会不会泄漏。

### 批次 2：冻结 review package

1. 根据 dry-run 反馈修 schema。
2. 固定 seed、排序、抽样 strata。
3. 输出 checksum-bound manifest 和盲审素材。
4. 用户导出后只读用户标签评分，不回填推理。
5. 建立 game-disjoint evaluator，得到 coverage-Pareto。

完成 A1/A2 后才进入 splitter/graph。

---

## 14. test10 首考前的逐项检查表

只有全部完成并再次得到用户明确批准，才能碰 test10：

- [ ] splitter frozen candidate 已在不参与调参的开发 holdout 上 wrong cut=0，且非零 true cut；
- [ ] connector frozen candidate game-disjoint wrong merge=0，且非零 coverage；
- [ ] role reject 在跨游戏 Gold 上 non-player promotion=0；
- [ ] team evidence 有真实 Gold，不再只靠 GMM posterior；
- [ ] named-number 有跨游戏 Gold 和 roster/version provenance；
- [ ] full pipeline observation conservation；
- [ ] collision=0；
- [ ] anonymous 与 named coverage 分开；
- [ ] unknown/pending 比例清楚；
- [ ] with/without court 同折报告；
- [ ] 三次 byte-for-byte 复现；
- [ ] 全测试、diff check、Trellis validate 通过；
- [ ] config/代码/权重/输入 SHA 冻结；
- [ ] 提前写好一次性 test10 evaluation 命令与输出目录，但不执行；
- [ ] 向用户说明冻结点、自动覆盖率和仍可能失败的场景；
- [ ] 用户再次明确回复批准。

首考后不允许基于 test10 反复调参再称首考。若失败，只把它变成下一轮已知失败集，另找真正 unseen 数据。

---

## 15. 工作区与提交纪律

- 当前 branch：`feat/rfdetr-bytetrack`。
- handoff 时 HEAD：`275acc39cd258df386cba98ae511673a72fba447`。
- 现有 43 个 modified/untracked 路径来自连续工作；不是垃圾。
- 本次最终交接不自动 commit。
- 旧交接备份：`SESSION_HANDOFF_HISTORY_2026-08-06.md`，SHA256
  `750f0fccb273b1d4f3de56b722c602b9321073bae6b4a48ecb12123528a481a7`。

提交前：

```bash
git status --short
git diff --stat
git diff --check
.venv/bin/python -m pytest -q courtstate
python3 ./.trellis/scripts/task.py validate 08-06-automatic-identity-coverage
```

只 stage 本任务明确文件。不要 `git add -A` 后不检查；不要把大型 outputs、模型权重、视频或用户隐私素材误提交。

---

## 16. 每轮给用户汇报的固定格式

```text
本轮目标：
完成了：
实际证据/产物：
测试：
关键指标：wrong merge / wrong cut / coverage / pending
是否读取 test10：否
仍未完成：
下一步：
是否需要用户人工：若需要，只给一个最小明确任务
```

禁止只说“完成了”“效果不错”而不给数字和产物路径。

---

## 17. 可直接复制给下一位便宜模型的启动提示词

```text
你接手的是 /Users/zhangwendong/basketball-sam。

先完整阅读 SESSION_HANDOFF.md；它是唯一当前权威交接，
SESSION_HANDOFF_HISTORY_2026-08-06.md 只用于历史追溯。
再阅读 .trellis/tasks/08-06-automatic-identity-coverage/ 的 prd.md、design.md、implement.md
以及 research 下 6 篇笔记。

绝对规则：
1. test10 仍封存。没有用户再次明确批准，不得打开、读取、列路径、抽帧或运行。
2. 用 .venv/bin/python。
3. 保留 unknown/pending/uncertain，绝不为覆盖率强行认人或合并。
4. 不能把 test11 人工反馈或 track ID 写进算法。
5. 不覆盖任何已有 outputs 版本；新结果建 vN+1。
6. 不得 git reset --hard / git clean / 回滚其他人的改动；未经用户要求不 commit。
7. 推理完成后才能读取 review fixture；所有正式输入/代码/config/输出要有 SHA256。
8. GMM posterior 不等于队别正确率，Wilson 下界不等于号码正确率，outlier 不等于裁判。

当前已知：
- 7 场开发 Gold：137 components / 7896 observations；assigned 6607。
- temporal clean：44 same / 50 different；7 held。
- cross-track owner single-review Gold：26 same / 100 different；10 uncertain + 2 conflict excluded。
- 当前 connector 零错基线只覆盖 6/26；post-Gold 候选 closure 9/26、wrong 0，但不是 unseen。
- multi-cue splitter LOO 仍会错切；自动 splitter 关闭。strict .25/.4/.5 只是下一 unseen 冻结候选。
- test11 strong number 只自动锁 t27=A#22，70/2240 observation=3.125%；t2/t18/t17 pending。
- test11 team posterior 保留 t2 transition，t17 只进入 outlier reject，不能称已识别裁判。
- 完整测试基线 497 passed；当前工作区已有未提交改动，先检查不要清理。

你的第一个任务不是写全局图，而是：
设计并实现 7 场开发数据的 checksum-bound、盲审、可 game-disjoint 评估的 role Gold
和 named-number Gold review package。先做小型 dry-run，写 schema、抽样 strata、unit tests、
missing/conflict/contamination 行为，再把产物与覆盖盘点汇报给用户。不得改 production 默认行为。

开始时先运行：
cd /Users/zhangwendong/basketball-sam
python3 ./.trellis/scripts/task.py current --source
git branch --show-current
git rev-parse HEAD
git status --short
.venv/bin/python -m pytest -q courtstate
git diff --check
python3 ./.trellis/scripts/task.py validate 08-06-automatic-identity-coverage

然后给用户一段简短现状复述和本轮小计划，再实施。每轮汇报实际路径、指标、测试、
test10_opened=false 和剩余风险；不要只说“效果不错”。
```

---

## 18. 最后一句判断

当前最客观的结论是：**“高精度、低覆盖的局部自动证据已经站住；全员连续身份还没有站住。”**
下一棒成功与否不取决于再找一个更大的 ReID 模型，而取决于能否把 role/team/number 的真实 Gold、
独立证据、全局 hard constraints 和 game-disjoint 零错门做完整。任何时候宁可留下 pending，也不要让一个错误身份通过传递闭包污染整场。
