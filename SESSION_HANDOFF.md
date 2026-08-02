# Basketball-SAM 会话交接（2026-07-30）

> 旧版（2026-07-20，号码锚定时代）已备份为 `SESSION_HANDOFF.md.bak-20260730`。
> 本文档供下个会话接续。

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
