# 第三场 CBA 进场 Runbook（2026-07-30）

> 目的:用户提供一场新的 CBA 比赛素材时,从进场到 readiness Gate 重审的全流程照单
> 执行。每一步给出真实 CLI 骨架(参数为占位符)、完成判据与 fail-closed 停点。
> 合同全文不复制,引用 `.trellis/spec/experiments/track-atoms/index.md` 的小节名。
>
> 远端纪律(全程有效):只用 bb198 GPU;跑前 `nvidia-smi` + `ps` 确认空闲,GPU 串行;
> CPU 密集段 `taskset -c 0-3 nice -n 10`;产物落 `/home/d0ng/basketball-artifacts/`
> **新目录**(不得覆盖已有目录);网络抖动停下来验证,不重启 EasyTier;GPU Gate 失败
> 不允许 CPU fallback;私有 label 不上传 bb198;代码同步用 `scripts/sync-to-198.sh`
> (先 `-n` dry-run)。

## 0. 名词

- `GAME_ID`:新比赛标识(如 `cba-test4`);`CLIP`:片段视频;`ART`:bb198 产物根
  `/home/d0ng/basketball-artifacts`。
- v2 对照:当前 readiness Gate 在 v2 seed 上失败 6 条(cba_scope_and_checksum_closure、
  game_separated_splits、gold_review_tier、tune_test_class_composition、
  sequence_frame_readiness、training_allowed_closure),见
  `outputs/training-readiness/audit-v1/`。v3 的目标是这 6 条全过。

## 1. 进场前置(素材合同)

- 确认素材:**competition=CBA**(非 CBA 一律失败关闭,见「跨帧率盲选与 detector
  bundle 合同」);单回合或连续片段;记录源 fps 与分辨率;记录拍摄/剪辑来源。
- **暴露等级判定**(三选一,写进后续 freeze 的 `--exposure-tier`):
  - `unseen`:历史上从未跑过 prediction/review → 可作 `final_test_eligible=true`
    候选;
  - `unreviewed_predictions_only`:有旧 prediction 但无人审 → 只能做参数冻结跨域
    审计;
  - `reviewed_or_tuned`:已审过或调过参 → 只能做开发审计,**不得改名洗成 unseen**。
- 放置:bb198 `~/basketball-sam/input_video/`(命名沿用 `cba_test<N>.mp4` 或
  `cba_<赛事>_<日期>.mp4`);素材不进 git、不上传任何外部服务。
- **人工节点**:暴露等级由用户确认(涉及历史素材是否看过),agent 不得自行拍板。

## 2. 冻结盲选 + detector(bundle 合同)

顺序固定:**先冻结盲选区间,再盲跑 detector,最后才开人工 Gold**。引用「跨帧率
盲选与 detector bundle 合同」。

```bash
# bb198,taskset/nice;--competition CBA 必填,非 CBA 失败关闭
python freeze_fps_aware_track_atom_audit.py \
  --competition CBA --game-id <GAME_ID> \
  --video <CLIP> --tracklets <TRACKLETS> --shots <SHOTS> \
  --video-frames <N> --fps <FLOAT> --exposure-tier <unseen|unreviewed_predictions_only|reviewed_or_tuned> \
  [--reference-fps 25.019607843137255] [--top-k N] [--frame-samples PATH] \
  --output $ART/<GAME_ID>-freeze-v1
```

- 跨 FPS 合同:frame span 按 `target/reference` half-up;每侧 sample count 按 `N-1`
  个时间间隔缩放后再加 1;score/appearance 阈值不随 FPS 改动。
- 冻结报告必须先输出 `detector_outputs_opened=false`、`identity_labels_opened=false`
  `labels_used=false`,再生成帧或跑 detector;nonlive shot 排除。

```bash
python detect_track_atom_boundaries.py ... [--gap-saturation-frames N]
python validate_fps_aware_detector_bundle.py \
  --selection <FREEZE>/selection.json --materialization <...> \
  --gap <...> --continuous <...> --output $ART/<GAME_ID>-bundle-v1
```

- **完成判据**:bundle validator 通过(shots 连续覆盖、帧 checksum 全对、detector
  参数按 FPS 缩放、缺图/描述子统计为 0);selection 四个安全 flag 为 false。
- **停点**:shots 覆盖不全、帧 checksum 变、非 CBA、`unseen` 被质疑 → fail-closed。

## 3. 人工审核与 Gold(全部有人工节点)

按序推进,每步的产物都 checksum 绑定上一步(见「整轨完整性与 detector 覆盖审计
合同」「未覆盖混轨的首轮匿名二分合同」「终端相邻对的 unresolved scope 合同」
「Lineage follow-up 与审核绑定合同」「谱系证据到保守身份组件的重放合同」):

1. **candidate-only 盲审**(build_track_integrity_review / 边界审核包):reviewer
   逐题 `same_identity` / `different_identity` / `uncertain`;只能报 provisional
   candidate precision,recall 保持 null。
2. **whole-track 普查**:冻结窗口内全部 ≥2 观察的 raw track,不按分数选题;单帧
   轨迹保留 unknown;默认 ≤1 帧/秒播放。
3. **impure 定位**(如有):`bisect_unresolved_impure_raw_tracks.py` 首轮匿名二分 →
   whole-segment purity 复验 → 终端相邻对(`build_impure_track_adjacent_review.py`)
   → `build_track_atom_lineage_followup.py` 关闭 cross-leaf join →
   `replay_track_atom_lineage_components.py` 保守重放(只 union 两端安全的 same,
   uncertain/unknown 一律断开)。
4. **独立双审 + 裁决**(关键 Gold 门槛):
   - **Gold-eligible 的唯一条件**:双审一致且非 `uncertain`;分歧进盲审裁决队列,
     裁决导入精确覆盖全部 disagreement;
   - 单审结果永远只是 `provisional_single_review`,**不构成 Gold**,不能进
     train/tune/test;
   - uncertain 不得折算成 same/different;不得为凑一致率改标签。
- **人工节点(不得伪造)**:全部双审与裁决、candidate/whole-track/相邻对的人工
  结论、court 绝对精度 GT 标注(步骤 4 之后,见第 6 节阻塞项)、Kali 商用许可
  拍板。agent 只生成盲审包、导入归档提交、做 checksum 对账。
- **完成判据**:双审导入校验通过(题目全集、唯一 review_id、规范标签、内容
  binding);裁决导入覆盖上一轮全部 disagreement;replay 输出观察守恒、
  `dropped_observations=0`、identity/training 关闭、双跑逐字节一致。

### 3.1 真实 decisions 导入命令(2026-07-30 合成干跑验证过)

页面导出(jsonl,每行 `{schema_version:1, review_id, review_order, label, reviewer,
review_seconds, source_binding_sha256}`)拿到后,在 track_atoms 目录执行;产物落
**新目录**,归档的 `submitted_decisions.jsonl` 是导出文件的字节副本:

```bash
# whole-track 普查导入(Reviewer A 导出 track_integrity_review.jsonl)
python evaluate_track_integrity_review.py \
  --review-package <REVIEW_WHOLE_TRACK_DIR> \
  --decisions <EXPORTED.jsonl> \
  --output <ART>/<GAME>-integrity-audit-v1
# 产物:track_integrity_audit.json(pure/impure/uncertain 计数,recall 恒 null)
# + submitted_decisions.jsonl + manifest.json

# candidate-only 导入(注意:package 必须双 ledger 构建,见下)
python evaluate_blind_candidate_review.py \
  --review-package <REVIEW_CANDIDATE_DIR> \
  --decisions <EXPORTED.jsonl> \
  --gap-predictions <GAP.json> --continuous-predictions <CONTINUOUS.json> \
  --output <ART>/<GAME>-candidate-audit-v1
```

- **candidate-only 包必须用 `--ledger gap.json --ledger continuous.json` 双 ledger
  构建**(本片段为 `review-candidate-only-v2`;v1 单 ledger 包与导入器的
  supplied==bound 集合校验不兼容,已弃用,保留未动)。
- 导入器 fail-closed:binding 改一字符、漏答 1 题、标签非法、review_order 不符、
  预测文件 sha 与包 binding 不符,全部拒绝且不产出目录(已用合成负例验证)。
- whole-track 报告无论结果都保持 `detector_boundary_recall=null`;impure 必须继续
  走无损二分/终端相邻对定位。candidate 报告只给 provisional precision,
  `recall=null`。
- 双审第二人(确认审)用同一页面独立作答、独立导出,导入器分别归档后再做一致性
  对账;一致且非 uncertain 才 Gold-eligible(见第 3 节双审段)。

## 4. 打包与指标审计(CBA-only,显式 competition)

引用「组件时序 KPR 与跨比赛泛化审计合同」「篮球时序身份基准种子合同」。

```bash
# component 路线(cba-test3 形态):
python build_component_temporal_kpr_audit.py \
  --competition CBA --component-result <REPLAY_OUT> --frames-dir <FRAMES> \
  --output $ART/<GAME_ID>-component-kpr-audit-v1
# 边界端点路线(cba-test1 形态):
python build_boundary_endpoint_audit.py \
  --competition CBA --detector-audit <AUDIT> --gap-predictions <GAP> \
  --continuous-predictions <CONT> --tracklets <TRACKLETS> \
  --frames-dir <FRAMES> --output $ART/<GAME_ID>-endpoint-audit-v1
```

- 两个 builder 都必须 `--competition CBA`(2026-07-30 起必填,缺失/非 CBA 失败
  关闭),manifest 顶层写显式 competition。
- **远端物化 + GPU pose/KPR**(bb198):`materialize_endpoint_video_frames.py` →
  `extract_boundary_endpoint_pose.py` → KPR embeddings;nvidia-smi + 最小 CUDA
  tensor Gate,失败不 CPU fallback;CPU threads 1–3;远端只放无标签公开账本。
- evaluator(`evaluate_component_temporal_kpr.py` / `evaluate_boundary_anchor_kpr.py`)
  会校验输入 package manifest 显式 `competition=CBA` 并在 evaluation 顶层写回;
  无论 AUC 如何固定 `threshold=null`、Gold/训练/生产关闭。

## 5. 建 v3 seed 并重审 readiness Gate

引用「篮球时序身份基准种子合同」「训练就绪 Gate 的失败关闭审计合同」。

```bash
python build_temporal_identity_benchmark.py --config <V3_CONFIG> --output $ART/<SEED_V3>
python audit_temporal_identity_training_readiness.py \
  --package $ART/<SEED_V3> [--package <OTHER_SEED>] \
  [--artifact-root <COPY_ROOT>] --output $ART/<SEED_V3>-readiness-v1
```

- v3 config 要求(对照 v2 的 6 条失败 Gate):
  1. `cba_scope_and_checksum_closure`:package/config/每个 source 的 manifest 与
     evaluation 都显式 `competition=CBA`(v3 起 source 自带,见第 4 节);
  2. `game_separated_splits`:**至少 3 场 game,显式分 train/tune/test**,同一 game
     不跨 split;禁止按 pair 随机切;test 不得复用已看过指标的 development audit;
  3. `gold_review_tier`:train/tune/test 的数据必须独立双审 Gold
     (`independent_dual_review`);development_audit 与 provisional 一律不合格;
  4. `tune_test_class_composition`:tune/test 各自同时含 same 与同队 hard-negative;
  5. `sequence_frame_readiness`:每侧 8–16 帧(4–7 帧只保留审计);
  6. `training_allowed_closure`:所有输入显式 training_allowed=true 才放行——
     这一步只能在 Gold 流程全部完成后由显式决策打开,agent 不得反向打开。
- **完成判据**:audit 退出码 0 且 `ready=true`;report 固定
  `training_allowed=false`/`advisory_only=true`;独立双跑逐字节一致。
- **停点**:任一 Gate 失败 → not_ready(exit 1),列出失败 Gate 停下补数据,不创建
  训练命令;输入缺失/checksum 不符 → exit 2,先修链路。

## 6. ready 之后(本 runbook 外,仅标注顺序)

1. 第三场素材进场(本文档)→ 2. 独立双审 Gold → 3. court 绝对精度 GT 标注(人工)
→ 4. Kali 商用许可确认(人工)→ 5. Gate ready 后才设计/训练时序身份模型
(dataset adapter `--mode training` 是唯一放行路径,见「时序 dataset adapter 合同」)。

## 附:人工节点一览(agent 不得伪造)

| 节点 | 谁做 | 证据 |
|---|---|---|
| 暴露等级确认 | 用户 | freeze `--exposure-tier` 选择 |
| 双审答题 | 两名 reviewer 独立 | 双审包提交 + checksum 绑定 |
| 分歧裁决 | 裁决人 | 裁决包,覆盖全部 disagreement |
| court 绝对精度 GT | 人工标注 | 冻结 GT 文件 + sha256 |
| Kali 商用许可 | 用户拍板 | 许可确认记录 |
| training_allowed 打开 | 显式人工决策 | 更新后的 source manifest |
