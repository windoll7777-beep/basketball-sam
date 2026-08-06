# Basketball-SAM 会话交接（2026-08-04 更新）

> 旧版（2026-07-20，号码锚定时代）已备份为 `SESSION_HANDOFF.md.bak-20260730`。
> 本文档供下个会话接续。

## 2026-08-04 大更新（覆盖下文 07-30 旧状）

**三次正式考核全部未过、全部封存**（合同：错并 0、错拆≤1、AUC≥0.90 且赢基线）：
v1 test4（AUC 0.786）、v4 test7（0.754）、LR test8（AUC 1.0 但错并 1/2）、
LR test9（AUC 0.925、错拆过、错并 6/19 挂）。test4/5/7/8/9 只能当调试料。

**关键根因（已证实）**：同框考场的 77 对 diff 全是"同帧两人"——生产里追踪器根本不可能
合并同框轨，考的是不会发生的错误；真正的生产风险（A 离场 B 进场被并轨）考场里为零。
同队相似球员（同球衣/肤色/头带，如 test8 13号→队友）几何与 KPR 外观都不可分——
外观路线到天花板，只有球衣号码能解。

**跨时段考场已建成**（`outputs/feature-fit/temporal-pairs-v1/`）：
- 账本 101 对（51 同/50 异，六族 gold 双审标签，0 未解析）
- 脚本：`build_temporal_pairs_ledger.py`（review_id→段对）、
  `materialize_temporal_pair_samples.py`（近锚点采样≤16 帧/侧）、
  `evaluate_temporal_identity_pairs.py`（LR 协议评估）+ 各自 pytest
- pose 1074/1075 命中；det-feats 1075 条；KPR embedding 已提取，
  `appr-temporal.jsonl` 有全部 101 对 d_appr
- 首测（train=test3+6, tune=test5+8, eval=未见过 test7+9, 36 对）：
  几何 6 特征 AUC 0.975、pareto 0并→2拆；加 d_appr 后 0并→10拆/1并→1拆
- 同框考场完整决策函数（同框闸门+LR）：135 对 0并/4拆（`fulldecision-v1.json`）

**核心管线脚本**：`fit_deterministic_identity_lr.py`（剔脏帧池化+LR 拟合+阈值调优+
完整决策模式，pytest 6 项）；剔脏帧实验证明无效（脏帧不是主因）。

**号码否决实测（2026-08-05 凌晨）**：双模型严格一致（各≥2 票多数）下，101 对里
双侧都有可信号码的仅 1 对、冲突 0 对——否决规则实际未触发，考场成绩维持
几何 6 特征 + d_appr：eval（test7+9, 36 对）0 并/10 拆、AUC 0.972
（`temporal-pairs-v1/eval-v4-numveto.json`）。教训：v1 近锚点采样落在换人过渡区
（两边都读到旧人号码）；v2 全段均匀采样稀释了稀疏的号码可读帧，覆盖率从
~25%/侧 掉到 12%/侧。**号码识别已被用户定调为商业化必经之路**，需按生产级
单独建设（可读性选帧、tracklet 时间轴聚合、独立读号金标考场、本地模型降成本），
不能依附身份对考场顺带做。GLM key 走环境变量 GLM_API_KEY（勿写文件）。

**号码单模型实测（2026-08-05 凌晨，重要）**：glm-4v-flash 单模型（v1+v2 票合并、
≥2 票多数）抓到 9 对冲突，对金标 **6 对 3 错**——误伤全是「两位数被遮一位」的
半位误读（25 号 → 一半帧读 20 一半读 5；开集下无法仲裁）。结论：开集单模型精度
不够一票否决（需 ~100%），但**用户已定调背号主工作 = 闭集识别 + 赛前花名册**
（记忆 `decisions/jersey-number-closed-set-roster-design`）：花名册先验直接消掉
半位误读，互斥约束做全局指派，号码时间轴冲突做实时纠错。验证捷径：用现有 6 场
votes 反推模拟花名册，离线量闭集锁定准确率，不用等新数据。

**未完成的跑批**：glm-4.6v-flash（用户指定免费模型）重读 v1+v2 全部 2180 张裁剪。
首跑 3 流×6 并发把免费额度打到 429 限流（93% 调用失败，已清洗错误票），
`read_jersey_numbers.py` 重试已加强（4 次、5s 递增退避），正以 3 流×workers2 低并发
重跑（task bash-j2m10qyz），输出到各 game 的 `jersey*/votes-46vflash.jsonl`。
**换会话若进程被杀不丢数据**（断点续跑），新会话重跑同一命令即可（需用户重贴
GLM_API_KEY；模型名 glm-4.6v-flash，max_tokens 2048，并发务必 ≤2/流）。
跑完后：量新模型开集精度 → 试更严否决门槛 → 不行就按花名册闭集路线建设。

**闭集花名册离线验证已完成（2026-08-05，本会话）**（结果 `temporal-pairs-v1/closed-set-offline-v1.json`，
详情记忆 `knowledge/jersey-number-closed-set-offline-validation`）：用完好的 flash+46v 票测三规则——
①argmax 开集锁定 17 对判定、冲突精度 5/9（4 误伤）；②票数反推模拟花名册结果与开集**完全相同**
（误读号自身攒票入册、真值 25 在 test5 全场 0 票，反推花名册不含真值）；③digit 级相容规则
误伤 4→0 但否决也 5→0（部分读与真不同 digit 层不可分）。**结论：离线重聚合无法验证闭集收益，
必须「真花名册写进 prompt 重读」**——下一步实验：带候选名单重读问题裁剪 ~60 张，看 25→20/5
能否纠正（GLM_API_KEY 在 46vflash 重跑进程 env 里；若用户能提供各 test 视频的 CBA 球队，
可用真实花名册做最诚实验证）。

**本地背号模型零样本对比已完成（2026-08-05，本会话）**：PARSeq（Koshkina 微调权重）与
uncertainty-jnr ViT-B 在 2180 张裁剪上实测（产物+对比 `outputs/jnr-compare/`，详情记忆
`knowledge/jersey-number-local-models-bakeoff`）：PARSeq 覆盖高但否决精度 36%、ujnr 输出
≈随机猜，花名册后处理（编辑距离映射/概率重归一）都救不回，legibility 分类器本身也水土不服
（67% 裁剪打 0 分）。**结论：足球训练的专用模型零样本全面输 GLM 开集（56%），本地模型要用
必须自有数据微调 legibility+STR 两级**。read_jersey_numbers.py 已加 `--roster` 闭集模式
（+2 测试，349 全绿）。

**人工金标小考场 + 生产读号模型拍板（2026-08-05）**：交互标注页
（`track_atoms/build_jersey_number_gt_review.py` + 模板 + 3 测试）让用户盲标，17 张人工金标
（`outputs/jnr-compare/human-gt-v1.json`）：**flash 88% > 46v 59% > ujnr 29% > PARSeq 12%**。
**用户拍板：以后读号统一用 glm-4v-flash**（记忆 `decisions/jersey-reader-production-model-flash`）。
flash 剩余错误全是「两位数只读一位/多拼一位」（3→31、13→3、25→20/5）——花名册闭集的直接靶子。
数据质量 flag：atom-dc9d8cc 金标 same 但左右帧队服矛盾，待复查。

**花名册闭集实验+决策函数接入已完成（2026-08-05，判决性）**（详情记忆
`knowledge/jersey-number-roster-integration-results`，数据 `roster-integration-v1.json`）：
①闭集纠正力实锤（25 号案例两侧锁 25）；②闭集 prompt 弃权崩塌→外置门（开集非弃权放行+
唯一 argmax≥3 票）后**否决精度 100%（4/4）、零误伤**；③裸闭集识别率 76% 略低于开集 88%
（部分读合法化），门控必不可少；④**否决不能参与调阈**（eval 错并 0→3 的教训），正确姿势
=外观阈值冻结+号码运行时覆盖；⑤eval 36 对 0并/13拆（基线 14 拆）——**瓶颈是覆盖率 2/36 对**。
flash 注意：max_tokens 只能 8（2048 必 400）。评估器已加 `--number-source roster` +
`--number-boost`（测试 3 项，355 全绿）。

**v3/真花名册/朝向进展（2026-08-05 凌晨续）**：
- 复查 7 对经用户裁决标 held（`held-pairs-v1.json`）：test9 六对为 f101~112 窗口轨迹漂移、
  test5 dc9d8cc 金标帧错；94 对硬锁否决精度 43%→57%。方法论：号码冲突可当金标质检器。
- **5 场对阵已识别**（视频记分牌自读 + CBA API 校验）：test3=03-20 江苏主vs广东、
  test5=03-11 山东主vs江苏（名单有 25！）、test6=03-24 深圳主vs江苏（4/4 命中）、
  test7=04-24 江苏主vs辽宁、test8=01-10 广州主vs四川；真名单在各 game 的
  `jersey-roster-exp/real-roster.json`。test3/test7 为中置信（7/13、7/12）。
- v3 真名单重读精度 45% 反低于模拟名单 57%：候选变多+朝向噪声帧被逼票 → 朝向门成关键。
- 朝向打分 `score_orientation_pose.py`（双肩可见+脸消失，本地 yolov8m-pose）试点验证：
  最高分帧正是人工金标 13 号那张。`crop_fullspan_jersey_crops.py --scores` 已接入。
- 队别：production tracks_team.jsonl 已拉回 6 场（test9 全命中；test3 金标谱系 key 对不上，
  备用 = `outputs/jnr-compare/scripts/team_color.py` 球衣色聚类，test9/test7 可辨）。

**v4 判决（2026-08-05 清晨）**：朝向选帧+真花名册+flash 3224 张重读（`eval_v4.py`）：
硬锁精度 33% 反降；交叠规则 0 误伤但只抓 1 对。误伤全是**半位误读落在真名册成员上**
（25→5, 5 号真实存在）。digit 探针证实个位像素级 0/5 两可。**结论：花名册成员资格不够，
收口必需 digit 分位投票 + 全局互斥指派**（详见记忆 `knowledge/jersey-number-v4-digit-ambiguity`）。
号码安全层（交叠 0 误伤）可直接用但稀疏；两档制大概率是最终形态。

**digit 分位终测（2026-08-05 清晨，收口前最终态）**（记忆 `knowledge/jersey-number-digit-voting-final`）：
`--digits` 两字符模式上线（-1 旧习污染已修，测试 13 项，365 全绿）。**双位全读锁：9 对判定、
误伤 0、否决 2/2、同号一致 6/6——号码层「开口即正确」三重复证成立**。决策函数终测
（eval 剔 held 30 对，阈值冻结+号码运行时覆盖）：**0并/8拆**（基线 11 拆，同号增益救 3 拆零代价）。
错拆 ≤1 在当前覆盖（eval 3/30 对有锁）达不到；互斥指派器备而未发（eval_assignment.py）。

**验收合同已修订（2026-08-05 用户拍板）**：收敛式验收——终局错并 0/错拆 ≤1 + 纠错时长分布
（提案：中位 ≤5s、p95 ≤15s）+ 同时在场临时错误 ≤2；原静态合同降级为两档制自动区准出线。
文档 `docs/plans/2026-08-05-acceptance-contract-amendment-convergence.md`，
记忆 `decisions/acceptance-contract-convergence-amendment`。

**学习型外观封存定论（2026-08-05，七连实验闭合）**：时序头 4 次（v4/v6/v6-fused）+
part-guided 3 次（v1 0.86 / v2-full 0.81 / v3-蒸馏 0.83）全部停在 KPR 水平，打不赢手工
LR 0.975；蒸馏证明强教师信号也转移不了跨场泛化。**学习线封存**（产物/测试/缓存可复现，
数据量 ≥10 场级可重启），记忆 `decisions/learned-appearance-line-sealed-20260805`。
旁证：part-guided 模型对 6 对 held 蛀洞对全部判「不像」，独立支持复查裁决。
test9 三版演示视频（裸追踪/外观合并/号码锚定）在 outputs/render-demo/。

**号码锚定安全复盘与修复（2026-08-06，取代上版 test11 结论）**：
- 用户已完成关键目检：`t17` 是裁判而非 21；`t2` 主要为红衣 2，纠缠时混入白衣 22
  和其他球员；`t18` 不是 22；`t27` 始终是白衣 22；旧 `A#22={2,18,23,27}`
  明确混入多人。人工事实已落 checksum 绑定 fixture：
  `courtstate/experiments/hota_eval/track_atoms/fixtures/test11-number-anchor-review-v1.json`。
- 客观根因不是“阈值还没调好”，而是旧合同本身错误：重叠被自动解释为同人双盒；
  LR 阈值以下直接挂锚；号码复用为 `obj_id`；逐帧 30 票被当 30 份独立证据；
  `--digits + --roster` 实际忽略 roster；team 简单多数且缺失 team 全塞 U 组。
- 恢复点 commit `3d525e1`（修复前 54 文件基线），基线测试 **416 passed**；
  安全修复实现 commit `0795cc3`。当前 Trellis 任务：
  `.trellis/tasks/08-06-number-anchor-gold-regression/`。
- 已改为 fail-closed：重叠默认 pending（仅精确人工 waiver 可并）；LR 只 rank proposal；
  team top_fraction<0.80 或少于 3 票即 unknown；subject crop 与邻人重叠>0.10 拒读；
  partial/单位数必须由队级 roster 唯一解释；连续帧按 bout 只算一票；出现第二号码解释
  即拒锁；role/team/purity override 显式落盘。
- 输出不再 `obj_id=号码`：每个内部 entity 获唯一整数 obj_id，号码/队伍/决策层/源轨
  分列保存。test11 新安全输出 2240 行，帧内 obj_id collision **0**（旧版 162/251 帧
  有 collision）；只有人工确认 `t27→A#22`，其余 33/34 pending，`t17/t2/t18`
  均未晋升。这里的 1/34 是诚实安全覆盖，不是效果已收口。
- 新单命令回归：
  `.venv/bin/python courtstate/experiments/hota_eval/track_atoms/evaluate_number_anchor_gold_regression.py --output outputs/number-anchor-gold-regression-v1`
  checksum 绑定 7 场双审 Gold（137 component/7896 observation）、101 temporal ledger
  中 94 clean + 7 held、test9 smoke、test11 fixture；当前报告 passed 且
  `test10_opened=false`。**重要：Gold/94 对在当前 LR rank-only 政策下自动覆盖=0，
  因此这个 pass 证明零错并/unknown 不晋升的安全性，不证明全员身份准确率。**
- 收口验证：`.venv/bin/python -m pytest -q courtstate` = **439 passed, 8 warnings**；
  regression report sha256=`69a8e6f4...a223e9`，安全版 test11 tracks
  sha256=`2e11ed85...ce7482`。warnings 均为既有 PyTorch nested-tensor 提示。
- test9 旧 digit votes 没有新 `subject_safe=true` 证据，smoke 因此 **0 自动锁、24/24
  pending**（2434 observation、帧内 collision 0）；旧 `t6/t9→#77` 只保留为历史诊断，
  不冒充新安全合同下的自动结果，旧 t23→#14 错挂不会再发生。

**严格下一步**：① 先跑全量测试并提交本任务实现；② 为 pending 队列做可操作的人工
验收页，优先 team_unknown / suspected_impure / role_unknown；③ 用 7 场 Gold 增补真正
的号码/team/crop 预测绑定后再谈提升自动覆盖，不能把“全 pending”包装成算法准确；
④ 场上坐标仍未在 test11 产出（原结果 2240 行 court_x/court_y 全 null），身份修复后需
单独接 court-space 管线；⑤ **test10 继续封存，首考前必须再次向用户请求批准。**

---

# 以下为 2026-07-30 旧交接

## 一句话现状

北极星 goal(goal mode active)：**陌生 CBA 单回合 → 全员连续轨迹 + 场上坐标**。
2026-07-30 CBA 时序身份交接（`4e5b514` 系列）要求的第一步——**训练就绪 Gate——已完成**；
tracklets → 场上坐标时序的端到端编排器已在 bb198 真实 500 帧片段 A/B smoke 通过。
当前数据**不能训练**：v2 seed 经 Gate 审计为 `not_ready`，阻塞在"只有两场、全部
development_audit、无独立双审 Gold"。

## 本会话（2026-07-30）落地的五件事

1. **训练就绪 Gate**:`courtstate/experiments/hota_eval/track_atoms/audit_temporal_identity_training_readiness.py`
   —— 只审计不训练，8 条 Gate,checksum 闭环重算（不信任 manifest 自报值）,fail-closed
   (Gate 失败 exit 1 写完整报告；输入缺失/篡改 exit 2 不写报告）。v2 实跑 not_ready,
   失败 6 条 Gate(cba_scope、game_splits、gold_tier、tune_test 组成、帧长 8–16、
   training_allowed)。测试 20 个。
2. **v2 链路 4 脚本显式 competition**:`build_boundary_endpoint_audit.py` /
   `build_component_temporal_kpr_audit.py` 新增必填 `--competition CBA`;
   `evaluate_boundary_anchor_kpr.py` / `evaluate_component_temporal_kpr.py` 校验输入
   package manifest 显式 `competition=CBA` 并写回 evaluation 顶层。历史 v2 产物不重建
   (Gate 1 fail 保持）,v3 起 source 才自带 competition。
3. **dataset adapter(V1 只读）**:`build_temporal_identity_dataset_adapter.py`——加载前
   强制 readiness Gate 绑定（report + audit manifest 双重 checksum 绑定本 package，防
   冒名 ready 报告）;`--mode training` 在 ready=false 时拒绝，`--mode audit` 产出
   8–16 目标窗口视图（不足 8 帧只 mask 不复制、超 16 按 anchor 侧截断）。测试 10 个。
4. **H 时序平滑（opt-in)**:`court_h_temporal_smoothing.py`（纯标准库）+
   `court_project_tracklets.py` 的 `CP_H_SMOOTH=1`——median+MAD 剔除单帧爆 H、最近
   有效帧插值、`h_source=sampled|interpolated|representative_fallback`、有效不足回退
   代表 H;**默认输出逐字节兼容**。测试 10 个。
5. **端到端编排器 + bb198 真实 smoke**:`run_court_space_pipeline.py`（五 stage 子目录
   + schema 门 + run_manifest checksum 链 + motion-only 硬守卫）。bb198 用 07-14 生产链
   500 帧产物（4337 行、42 tracklet、单 live shot）跑 A（平滑开）/B（对照）均 EXIT=0:
   平滑 16/16 有效、0 剔除（该段无异常）;**inside 行 3176 vs 2762(+414)**；长命
   tracklet 最坏相邻帧抖动 **494cm → 266cm**，中位 7.6–7.8cm;manifest 链完整。测试 12 个。

## 数据副本与产物位置（本机）

- `outputs/training-readiness/`:`cba-frozen-copy/`(v2 冻结产物无污染副本，路径保持
  结构）、`audit-v1/`、`audit-v2/`（双跑逐字节一致证明）、`dataset-adapter-audit-v1/`。
- `outputs/court-space-smoke/`:`hsmooth-v1/`、`baseline-v1/`（各 run_manifest.json、
  court_H.jsonl、player_court_tracks.jsonl)+ `compare-summary.json`。
- bb198 对应产物：`/home/d0ng/basketball-artifacts/court-space-pipeline-smoke-{hsmooth,baseline}-v1/`。
- 原始冻结路径 `~/.codex/visualizations/...` 全程只读，不得写入。

## 未提交改动（等用户确认才 commit,`git status` 可见，共 6 批）

1. track_atoms:readiness Gate + 测试（新增 2 文件）;
2. track_atoms:4 脚本 competition + 4 测试适配（改 8 文件）;
3. track_atoms:dataset adapter + 测试（新增 2 文件）;
4. hota_eval:H 平滑模块 + court_project_tracklets 接入 + 测试（新增 2 改 1);
5. hota_eval:run_court_space_pipeline + 测试（新增 2);
6. spec/文档：track-atoms index（三个新合同小节）、court-calib（两个新合同文档 +
   index 登记）、`docs/devops/198-remote.md`(court-space smoke 段）、本 handoff 与
   第三场进场 runbook（见下）。
另：本机 `.venv` 新装 `pytest` + `opencv-python-headless`（跑 cv2 依赖测试用，隔离环境）。

## 2026-08-01 接续:simultaneous 难负样本链打通

- 根因:07-31 ad-hoc 回填把 team 写成 `observed_team`,而 simultaneous builder 合同
  读 `source_team` → 全部门控返回 None,exit 2。
- 落地正式脚本 `track_atoms/backfill_component_source_team.py`(测试 6 个):按
  `(shot_id,tracklet_id,frame_idx)` 回填 `source_team`,checksum 绑定证据源,
  fail-closed。bb198 产物 `lineage-components-team-v2/`(v1 字段名错误,留作审计
  痕迹,勿删勿用)。
- benchmark 重建成功:10 对(7 same + 3 同帧同队难负)、116 样本/20 序列;
  评估链 materialize → pose 116/116 → KPR 116/116(TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1,
  checkpoint SHA 已核对)→ evaluate 全过。
- 结果 `simultaneous-component-benchmark-eval-v1/kpr-evaluation.json`:
  hard_negative_rank_auc=0.952,但非完全分离(1 难负 ≤ same max,1 same ≥ 难负 min)
  → threshold=null,status=generic_kpr_temporal_signal_insufficient,decision 维持
  "generic KPR 只作 weak evidence,继续攒 CBA Gold 训篮球时序编码器"。
- 本机副本:`outputs/gold-cba-test3-500/{lineage-components-team-v2,
  simultaneous-component-benchmark-v1,simultaneous-component-benchmark-eval-v1}/`
  (manifest/评估 JSON;frames、pose、embeddings 留 bb198)。

## 2026-08-02 接续:双审 Gold 冻结完成(cba-test3-500)

- Reviewer B(d0ng)69 题确认审导出,与 A 对账 67 题:50 一致 Gold、17 进裁决
  (10 软分歧 + 7 双 uncertain,零迎面冲突);用户裁决 18 题(含 localized 补答):
  12 落定、6 held uncertain。localized 双审 2/2 Gold。
- **Gold 标签账本** `gold-labels-v1/`(consolidate_gold_labels.py):69 题全覆盖,
  63 Gold-eligible(52 agreed + 11 adjudicated)、6 held。
- **Gold 组件重放** `lineage-components-gold-v1/`(replay_gold_components.py):
  review_tier=independent_dual_review、provisional_single_review=false;
  全窗口 1083 观察闭合守恒(849 assigned + 234 unknown、dropped=0)、23 个 Gold
  组件(8 lineage + 3 终端碎片 + 10 纯轨迹 + 2 localized)、双跑逐字节一致。
  裁决翻转的 acd7 叶子(28 obs)按合同落 unknown,1:11 组件 111→83 obs。
- 私有标签(gold_labels、对账/裁决归档)只留本机;公开组件产物已归档 bb198
  freeze 目录。
- 可选后续(方案 B,未执行):为翻转的 3 叶子 + 1:1(共 ~155 obs)追加二分 +
  新一轮双审救回 Gold。

## 2026-08-02 第三场进场:test4(unseen)

- 素材:`~/Downloads/test4.mov`(1280x720、25fps、269s/约 6720 帧、h264),用户确认
  competition=CBA、**暴露等级 unseen**(可作 final_test 候选)。
- 已上传 bb198 `~/basketball-sam/input_video/cba_test4.mov`,双侧 sha256 一致
  (`c19cb1dc4bf60481e535284eac3f54fb517e629eab462d592a63e31aa7c0691d`)。
- 生产链驱动 `scripts/production-chain-intake.sh`(复刻 07-14 链:dump_detections
  NMS 0.70 → detect_shots(sam3_venv scenedetect)→ run_tracklets_per_shot
  occluboost → team_cluster),产物目录 `/home/d0ng/basketball-artifacts/
  production-chain-test4-<ts>`(记录于 bb198 `/tmp/intake-test4-outdir`)。
- 其后按 `2026-07-30-third-game-intake-runbook.md` 第 2 节起:冻结盲选
  (`--exposure-tier unseen`)→ detector bundle → 双审 Gold。

## 2026-08-02 深夜:v3 ready=true,训练解锁

- test5 全链完成:A 侧 85 题(5 轮二分+终端+谱系,一次链不全重答 22)→ d0ng B 审
  85 题 → 对账 69 Gold/14 双 unc/2 真分歧 → 用户裁决 2 题(均 uncertain held)→
  Gold 账本 + 重放 25 组件(983+80=1063 守恒)→ tune pair 包 36 对(15 same+21
  难负)→ KPR AUC 0.937(threshold=null)。
- v3 三场 seed:train=cba-test3(44)、tune=cba-test5(36)、test=cba-test4-shot4(33),
  113 对(36 same+77 难负)、226 序列 8–16 全合规、0 排除。
- Gate 7/8 后用户明确批准开闸 → `open_training_allowed.py`(测试 3 个,checksum
  级联重绑 + 决策留痕 training-decision-v1.json)→ **audit-v3-final:8/8 全过,
  ready=true**。
- **下一步:设计并训练篮球时序身份模型**(dataset adapter `--mode training` 是唯一
  放行路径;generic KPR 只作 weak evidence baseline)。test=cba-test4-shot4 是
  unseen final test,训练/调参不许碰。
- 剩余人工节点(不阻塞训练):court 绝对精度 GT 标注、Kali 商用许可拍板。
- 测试 272 全过。

### 附:v3 草稿过程记录(被上节取代)

- Gold pair 链(coder 子代理):_validate_component_result 支持 independent_dual_review
  tier;gold team 回填两场;simultaneous gold 包 test3(train)=44 对(9 same+35 难负)、
  test4(test)=33 对(12 same+21 难负),序列全部 8–16;KPR 评估 AUC test3 0.956 /
  test4 0.770,均 threshold=null(generic KPR 维持 weak evidence)。
- seed builder 兼容 gold simultaneous 形态(private_pairs/sequences 展开、pair 级
  review_tier 透传)。`outputs/training-readiness/seed-v3-draft/`:77 对(21 same+
  56 难负)、1226 样本、154 序列、0 排除。
- Gate(audit-v3-draft,exit 1):**5/8 过**(cba_scope、gold_review_tier、
  cross_split_leakage、sequence_frame_readiness、output_hygiene);失败 3 条全是
  结构性预期:game_separated_splits(缺 tune 第三场)、tune_test_class_composition
  (tune 空)、training_allowed_closure(人工拍板项)。
- 测试 268 全过;commits:93a70bd/b6fd517/597107f(+72398c4 Gold 重放扩展)。

## 2026-08-03 凌晨:v1 首考未过、v2 入库,等新素材

- 验收合同已冻结(spec「v3 时序身份模型验收合同」):test 考一次、考不过作废需
  新场、不达标维持 motion-only;硬指标=错并 0/21、错拆 ≤1/12、AUC≥0.90 且
  >基线 0.7698。
- **v1(纯 KPR 外观,26 万参数锚定残差头)test 一次性考核:三条全挂**——错并
  1/21、错拆 7/12、AUC 0.786;按合同 test=cba-test4-shot4 **已封存作废,严禁再
  对其跑任何推理/评估**;epoch 0 ≡ generic 基线的锚定结构保证不劣于基线。
- **v2(运动/轨迹融合,27 万参数)入库**:逐帧 12 运动通道 + pair 级 8 维(连接
  外推误差等),tune AUC 0.9556 > v1 0.9397 > 基线 0.9365,错并 0、错拆 4/15;
  增益真实但有限,瓶颈判定为数据量而非容量。**v2 全程未碰 test**。
- 产物 `outputs/temporal-identity-model-v{1,2}/`(权重/阈值/记录/checksum 绑定);
  测试 313 全过;spec §6/§7 已登记 v1 结果与 v2 对比。
- 下次考核路径(训练记录已写):新 seed 的 train 仍 ~50 对 → v2 结构直接重训考;
  能扩到 100+ 对 → v2+扩 train 再考。**优先扩数据,不再加容量**。

## 阻塞与下一步(严格顺序)

1. **用户提供 1–2 场新 CBA 素材**:一场扩 train、一场当新 unseen 考场(test4
   已作废)→ 走 test5 同款半天进场(生产链→盲选→双审→Gold→并入新 seed);
2. **court 绝对精度 GT 标注**(人工,不阻塞训练线);
3. **Kali 商用许可确认**(人工拍板)。

## 纪律重申

- fail-closed:输入缺失/checksum 不符/格式非法一律停下，不降级、不硬造;
- **未过 readiness Gate 不训练、不产生伪标签**；生产默认永远 motion-only;
- 私有 label 不上传 bb198;GPU 只在 bb198,GPU Gate 失败不允许 CPU fallback;
- agent 不得伪造人工节点（双审、裁决、court GT 标注、许可拍板、training_allowed 打开）。

## 机器与网络（仍然有效，踩过坑）

- **bb198 = GPU 运行机**:`d0ng@192.168.22.198`（密码 `qpw[`,ssh 别名 `bb198` 已配
  key 免密）,RTX 3060 Ti 8G,`/home/d0ng/.venv/bin/python`（有 cv2/torch/ultralytics/
  boxmot;**无 scenedetect**——编排器有现成 shots.jsonl 时用 `--shots` 绕过 detect_shots)。
- 远端纪律：GPU 串行（跑前 `nvidia-smi` + `ps`);CPU 密集 `taskset -c 0-3 nice -n 10`;
  产物落 `/home/d0ng/basketball-artifacts/` **新目录**；网络抖动停下验证，**不重启
  EasyTier**；长任务 nohup；代码同步 `scripts/sync-to-198.sh`（先 `-n` dry-run;
  代码 only，自动排除数据/权重/jsonl)。
- **Kali 资产**:`~/kali_assets/`(`model_test.pth`、`kalicalib/`、`config/`);
  **`--kali-root` 必须指 kalicalib 包的父目录**（即 `~/kali_assets`,2026-07-30 踩过，
  详见 `docs/devops/198-remote.md` court-space smoke 段）。
- 本机（bb3 / Mac）:`zhangwendong@10.126.126.2`（EasyTier)。历史备注：
  10.126.126.3 曾是本机 VPN 接口地址的混淆点；号码锚定时代的 Antigravity/9router
  VLM 通道已不活跃，若重启 VLM 读号需重新确认通道（2026-07-21 号码锚定交付见
  `.trellis/tasks/07-15-reid-production-validation/research/2026-07-21-number-anchor-overnight-deliverable.md`)。

## 新会话第一句话建议

> 读 basketball-sam/SESSION_HANDOFF.md。现状：readiness Gate 已落地且 v2 not_ready,
> 端到端 court-space 链路已在 bb198 smoke 通过。下一步等用户提供第三场 CBA 素材，
> 然后按 2026-07-30-third-game-intake-runbook.md 执行进场流程。
