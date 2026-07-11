# Journal - zhangwendong (Part 1)

> AI development session journal
> Started: 2026-06-28

---



## Session 1: Trellis 工程框架接入：从 superpowers-zh 切换到 Trellis 双包规范

**Date**: 2026-06-28
**Task**: Trellis 工程框架接入：从 superpowers-zh 切换到 Trellis 双包规范
**Package**: consumers
**Branch**: `feat/rfdetr-bytetrack`

### Summary

把 basketball-sam 从 superpowers-zh 切到 Trellis monorepo 双包规范（consumers + experiments），写 8 个 spec 文件 + 1 guide，重写 CLAUDE.md，关闭 auto_commit

### Main Changes

# Journal — 2026-06-28

## Branch

`feat/rfdetr-bytetrack`

## Title

Trellis 工程框架接入：从 superpowers-zh 切换到 Trellis 双包规范

## Commits (8)

```
e0dbb66 chore(task): archive 06-28-superpowers-zh-deprecation
57f068c chore(task): archive 06-28-experiments-spec-write
f209a00 chore(spec): 新增 experiments 包规范
0f48d9c chore(task): archive 06-28-consumers-spec-write
65962ba chore(spec): 重构 .trellis/spec 匹配 consumers CV 脚本工具集
354103c feat(consumers): tracks.jsonl → overlay mp4  [pre-existing]
86d1b09 feat(runner): tracker selector ...            [pre-existing]
a44e56b chore(gitignore): ignore .omc ...              [pre-existing]
```

## Summary

把 basketball-sam 项目从 superpowers-zh（20 个 skill 的中文汉化版）切换到 Trellis（项目工程框架），建立项目级规范体系。

## What changed

### 新增
- `.trellis/spec/consumers/{index,scripts/index,tracks-io/index}.md` — CV 脚本工具集规范
- `.trellis/spec/experiments/{index,sliding-window/index,sam3-inference/index,team-clustering/index,court-calib/index}.md` — R&D 脚本规范
- `.trellis/spec/guides/spec-layout-thinking-guide.md` — monorepo spec 布局约束
- `.trellis/tasks/06-28-*` — 4 个 task（3 spec + 1 deprecation）

### 删除
- 16 个 superpowers-zh skill（brainstorming/executing-plans/verification-before-completion/test-driven-development 等）
- 4 个 Trellis 模板 spec（backend/database-guidelines 等 + frontend/ 全套）

### 修改
- `CLAUDE.md` 43 行 → 137 行：从 superpowers-zh 切换到 Trellis
- `.trellis/config.yaml`：注册 2 个包 + session_auto_commit: false

## Key Decisions

### D1: 双包 monorepo
项目代码在 `courtstate/consumers/` 和 `courtstate/experiments/`，分别注册为 Trellis package。spec 树与代码路径 1:1 映射。

### D2: spec layer 必须是子目录
最初把 3 个 spec 文件直接放 `consumers/` 根目录，导致 `_scan_spec_layers` 扫不到（`packages_context.py:30-36`）。纠正为 `consumers/scripts/index.md`、`consumers/tracks-io/index.md`。把这个坑写进 `guides/spec-layout-thinking-guide.md`。

### D3: experiments vs consumers 边界
两个包功能重叠（sam3_inference vs sam3_run_v9/v10、team_clustering vs sam3_overlay）。明确边界："experiments = R&D 探索，consumers = 稳定路径"，并写明"迁出条件"。

### D4: 4 个中文 skill 迁到 zh-cn/
chinese-code-review / chinese-commit-conventions / chinese-documentation / chinese-git-workflow 不依赖 superpowers-zh 框架，迁到 `.claude/skills/zh-cn/`，显式调用。

### D5: session_auto_commit 关
Trellis 默认会自动 commit journal/archive 改动。在 `config.yaml` 设 `session_auto_commit: false`，避免 commit 噪音；journal 写盘但不自动 git。

### D6: install 验证
`@mindfoldhq/trellis@0.6.5` 通过 `npm install -g` 安装，与 GitHub 官方 README 一致。`trellis upgrade` 显示已是 latest stable。

## Tasks (4 archived)

| Slug | Archive path |
|------|--------------|
| `smoke-test-init` | `archive/2026-06/06-28-smoke-test-init` |
| `consumers-spec-write` | `archive/2026-06/06-28-consumers-spec-write` |
| `experiments-spec-write` | `archive/2026-06/06-28-experiments-spec-write` |
| `superpowers-zh-deprecation` | `archive/2026-06/06-28-superpowers-zh-deprecation` |

## Open questions

- `experiments/sliding_window/patch_sw_v8.py` 是当前最佳版本（基于"取版本号最大 + wc -l 非空"规则）；下次新增 v9 时必须更新 spec
- `experiments/sam3_inference/` 与 `consumers/sam3_run_v9/v10.py` 边界仍模糊——下次有具体 SAM3 策略对比需求时再细化
- Trellis workflow.md 没覆盖到"已有项目接入 Trellis"的工作流（模板假设 init 时无 .trellis/）；后续如有需要可写个 bootstrap guide

## Lessons

1. **spec 不能空挂在 package 根目录**——monorepo 模式下 layer 必须是子目录。这是 Trellis init 模板没说清的硬性约束。
2. **superpowers-zh 与 Trellis 功能大面积重叠**——brainstorming/writing-plans/executing-plans/verification-before-completion 都被 Trellis 对应能力替代。两者并存会产生"AI 应该用哪个"的决策噪音，必须二选一。
3. **写 spec 时最难的是"evolve-friendly"**——sliding_window 7 个版本的演进规则需要明确"新增版本必须更新 spec"这种强制动作，否则实验孤儿化。
4. **CLAUDE.md 不该承载 framework 引导**——它应该是项目级 README + 框架入口指针，详细 workflow 放 `.trellis/workflow.md`（Trellis 自动管）或 `.omc/wiki/`（OMC 自动管）。

## Next steps

- 跑 1-2 个真实代码任务，验证 Trellis flow（task create → implement → check → finish-work）
- 如发现 spec 有空缺，回填 `.trellis/spec/<package>/`
- 评估是否需要 `trellis-parallel-implement` 扩展（`coldwateryi/trellis-claude-workflow`，stars=1）

## Tooling notes

- Trellis 0.6.5 安装路径：`~/.nvm/versions/node/v22.22.0/lib/node_modules/@mindfoldhq/trellis`
- `get_context.py --mode packages` 是验证 spec 注册是否生效的标准命令
- `task.py archive` 默认 commit 已关，改 `session_auto_commit: false`


### Git Commits

| Hash | Message |
|------|---------|
| `65962ba` | (see git log) |
| `f209a00` | (see git log) |
| `e0dbb66` | (see git log) |

### Testing

- [OK] (Add test results)

### Status

[OK] **Completed**

### Next Steps

- None - task complete

---

## 2026-06-29 A/B 对比 ByteTrack vs BoT-SORT (task 06-29-ab-bytetrack-botsort)

**口径**: 固定 RF-DETR(weights/rfdetr_basketball) + cba_test1.mov + conf 0.30,只换 tracker。
- A = rfdetr_botsort_run.py → 实际跑出 **BoostTrack**(boxmot 默认,非 occluboost)
- B = sv_bytetrack_run.py → supervision **ByteTrack**

**结果**(全量 913 帧,198 bb_venv):

| 指标 | A BoostTrack | B ByteTrack |
|------|-------------|-------------|
| id 数 | **125** | 169 |
| 连续度均值 | **0.65** | 0.45 |
| 连续度中位 | **0.82** | 0.30 |
| 短命(<5帧) | 26% | 15% |

**结论**: **BoostTrack(A)更稳** — id 少 44 个,连续度中位 0.82 vs 0.30(碾压)。ByteTrack 连续度中位 0.30 是硬伤:频繁丢 id 重分配。验证了 e018/主路默认 boxmot 的决策。

**注意**: supervision.ByteTrack v0.28 已 deprecated,v0.30 移除。

**产出**: 198 /tmp/ab_a_botsort_full + ab_b_bytetrack_full(待 overlay + 是否拉回)

---

## 2026-06-29 串号排查 + 2025 SOTA 调研 (续 task 06-29-ab-bytetrack-botsort)

### 框抖动 vs id 串号 — 两个独立问题
1. **框抖动**: RF-DETR 每帧检测框位置/尺寸不稳 → EWMA 平滑(`smooth_tracks.py`, alpha=0.2 跳变>120px 重置)。**已解决**
2. **id 串号**: 球员交错时 IoU 关联把号码跟到错的人 → tracker 参数调到天花板

### 串号排查全过程 (4 轮参数实验,基线 exp2 conf0.5)
| 实验 | 串号次数 | 长命id | 结论 |
|------|---------|--------|------|
| exp1 conf0.3 | 546 | 10 | 低分噪声框多 |
| **exp2 conf0.5** | **339** | **11** | ✅ 参数最优 |
| exp3 收紧new_track/dup_iou | 358 | 10 | 负优化 |
| exp4 更松recovery | 372 | 9 | 负优化(误合并) |
| exp5 lambda_emb=3.0 | 365 | 8 | ReID权重过高负优化 |

**结论**: 串号 339 是参数天花板。根因 = RF-DETR 只给泛化 player 类,无球队/号码信息,纯 IoU+通用osnet ReID 无法区分交错的相似球员。

### 关键 bug 修复 (本次)
`rfdetr_botsort_run.py` ReID 死开关: 传了 reid_model 但漏 `with_reid=True`(boxmot 默认 False)。修复后长命id 6→11。

### 2025 SOTA 调研结论 (减串号突破方向,按ROI)
1. **Team Clustering(最务实)** — KMeans 球衣HSV/LAB颜色聚类,id限队内。参考 [football_analytics_cv](https://github.com/Smithaker10/football_analytics_cv) `team_classifier.py`(取上躯干15-60%高度做特征)。**项目已有 `experiments/team-clustering/` 雏形(player_red/player_blue 类)**
2. **Jersey Number OCR** — [CVPRW2025 uncertainty-jnr](https://github.com/lukaszgrad/uncertainty-jnr) 85.62% tracklet准确率;[篮球号码数据集](https://universe.roboflow.com/roboflow-jvuq/basketball-jersey-numbers-ocr)
3. 专用球员ReID(替osnet): [jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline) 的 Centroid-ReID
4. [roboflow/trackers](https://github.com/roboflow/trackers) RF-DETR官方栈(工程更顺,不解决根因)
5. SAM2/3 mask propagation 抗遮挡(项目已有 sam3_* 脚本,作遮挡恢复辅助)

**落地路径**: Team Clustering(方向1,复用已有雏形)→ 评估队内5v5串号 → 加号码OCR(方向2)→ SAM3遮挡恢复(方向5)

---

## 2026-06-29 Team Clustering 球衣分类 (task 06-29-team-clustering-id-fix)

**实现** `courtstate/consumers/team_cluster.py`:按帧 HSV+LAB + KMeans + 时序投票球衣分类。

**关键调优**:
- 根因1: 球衣区域抓错(混入背景/邻居) → 内收上躯干 25-55%h/30-70%w
- 根因2(主因): **44% player 框互相重叠**(紧贴/多人框),抓色混入邻居 → calibration 仅用孤立框(IoU≤0.1)
- 修复后 ratio 0.73→0.57(接近理想0.5),大部分队区分清

**边界(重要认知)**: team clustering **不解决 id 互换**(593次,tracker关联层)。颜色标签跟随 id,id横跳时标签随之错位。你在视频看到的"框框互换"就是 id switch,team clustering 救不了。

**id 互换的真正解法**(另立方向):
- 号码 ReID(球衣号码是唯一ID,比颜色可靠)
- SAM3 遮挡 mask 恢复(项目已有 sam3_* 脚本)
- 换 tracker 关联策略

**成果价值**: 球衣分类是独立可复用能力(可视化/战术板/号码识别队内限定),不绑死在根治 id 互换上。

**产出**: 198 `/tmp/team_full3`(VOTE_WINDOW=15), NAS `ab_overlay_team3.mp4`

---

## 2026-06-29 B1b team约束id修正 — 负结果,已停 (task 06-29-team-constrained-tracking)

**尝试**: fix_id_swap.py,保守版(每个id强制成team众数)。

**失败原因**: stray frames=1856(占player row 20%),说明 **team标签本身误判严重**(颜色分类在这个视频不够准),不是id偶尔串号。当地基(team标签)20%错时,众数锁定锁死在错队上,修正放大错误 → 用户反馈"锁定后一直错"。

**关键认知**: 
- team聚类质量(20%误判)不足以支撑id修正,上层修正建立在错误地基上无意义
- 跨队互换269/593(45%),即便修对也只能砍45%,且修不对
- 这个视频两队球衣颜色让HSV+LAB聚类不稳(深色vs相近色混裁判)

**结论**: B1b走不通。根因回到检测/tracker层(id互换单纯靠后处理标签解决不了)。
id互换真正需要:号码ReID(唯一ID)或更强检测,后处理色标签是隔靴搔痒。

**保留**: fix_id_swap.py 入仓(代码可复用,当team标签质量达标时可用)。team_cluster改进(特征/更稳)或换视频是前置。

---

## 2026-06-29 号码ReID阶段0实测 — 决定性负结果 (task jersey-number-reid-feasibility)

**实测**: uncertainty-jnr ViT-B SoccerNet ckpt(86%准) → 61个篮球球员crop。
**结果**: 全样本 pred_score<0.05, uncertainty 0.93-0.99, pred_number集中"1"(瞎猜)。
**结论**: 免训练路线在本画质完全失效(域差距+分辨率门槛34-58px号区)。

**意义**: 号码ReID"唯一出路"被堵。要突破须(a)篮球微调(高风险,分辨率可能救不回)或(b)换更高清视频源。

**id互换至此三条路全验证**:
- EWMA(框抖)✅ 但非id问题
- team聚类(颜色)❌ 20%误判,救不了id互换
- 号码ReID ❌ 免训练失效
- 唯一未试:篮球微调号码 / 更高清视频 / 换更强tracker

环境踩坑: albumentations 2.0.8 SIGILL须降1.3.1; predict用PYTHONPATH=src。

---

## 2026-06-29 id互换调研彻底收敛 — 接受现状

号码微调放弃(卡数据): Roboflow权限不足, GitHub无现成数据集, 自标注~760张太费工。
前置验证已证: 号区放大crop后score仍0.01 = 域差距主导(非分辨率),微调理论上可解但数据门槛卡死。

**id互换全部低成本路验证完毕**:
- EWMA平滑: ✅解框抖(非id问题)
- team颜色聚类: ❌ 20%误判,救不了id互换
- 号码ReID免训练: ❌ 足球ckpt瞎猜(域差距)
- 号码微调: ❌ 数据获取卡死

**结论**: 接受id互换现状。根治需(任一): 自标注数据微调/换高清视频/换tracker关联,均大投入。
保留代码(smooth_tracks/team_cluster/fix_id_swap)作可复用资产。

---

## 2026-06-29 YOLO-pose 场地标定 — 阶段2 gate 未通过 (task yolo-pose-court-calib)

**数据突破**: reloc2 篮球场地关键点数据集(1468张,18点)成功下载 — id互换调研中首条数据门槛被打破的路。
**训练成功**: YOLO-pose (Pose mAP50 0.977), cba_test1 检测到关键点(域适配成功)。
**阶段2 失败**: 关键点算 homography 不稳。
- 单点x抖动35-198px(区域对不精准), 四点形状稳(3-6%)
- 但 H 中位抖动 0.95-15(需<0.05), 球员场地距离 CV 341%(比CourtDetector 256%还差)
- 主因: 球员跑出4点覆盖区(x324-1234 vs 框365-828), H外推误差爆炸

**核心认知**: 形状稳≠H稳。4点最小homography对抖动过敏, 多点RANSAC被乱点带偏。
关键点"区域对不精准"在算H时放大, 球员出框外推更放大。

**这条路与CourtDetector同病**: 关键点精度不足以稳定约束H。reloc2标注区域级不精准是根因。
保留 court_keypoint_calib.py + best.pt, 精度提升时可复用。

**id互换全线收敛**: EWMA✅框抖 / team聚类❌ / 号码ReID❌ / 号码微调❌数据卡 / 场地标定(YOLO-pose)❌精度卡 / 场地标定(CourtDetector)❌60%帧飞。当前条件无解,需更高清视频或更精标注。

---

## 2026-06-30 成熟视频追踪方案调研 — 结论 (task mature-tracking-solutions-research)

**核心**: 没现成成熟方案能直接消灭 player id switch。所有篮球/体育 repo 的 tracking 层都在用同一批通用 tracker (ByteTrack/DeepSORT/BoT-SORT),id switch 是关联算法结构性盲区,换 repo 绕不开。三条负结果 (team/号码/场地) 在这些 repo 里同样无解。

**验证过的 repo (gh 活跃度交叉确认)**:
- abdullahtarek/basketball_analysis (173★) — 你架构的成熟版镜像 (YOLO+ByteTrack+keypoint+homography+team+possession)。方向对,但 tracker 同 ByteTrack,id 天花板一致。可抄 possession/speed/distance。
- RoyFerguson0/basketball-analytics (1★) — YOLO-pose keypoint 思路来源,已用过 (阶段1过/阶段2挂)。
- SoccerNet/sn-tracking (101★) — 提供标准评测协议 (HOTA/IDF1/IDsw),不是 tracker。

**通用 tracker 增量排序**:
- OC-SORT (1113★) — boxmot 已收录,切 `VISION_TRACKER=ocsort` 即可对照,成本最低。观测中心+OOS 抗遮挡。
- Hybrid-SORT (AAAI2024, 263★) — 抗遮挡+相机运动,对症。boxmot 未收录需自接。
- StrongSORT (941★) — 外观+EMA+AFLink,但我 ReID 权重弱 (OSNet 足球域),外观层未必救回。
- BoT-SORT/ByteTrack — 已在用 / baseline。

**关键缺口**: 一直缺定量评测 (id switch 只能"看着乱")。下一步应先建 HOTA/IDsw 评测脚本,把视觉判断变硬指标,再定哪个 tracker 真有增量。

**下一步建议 (按性价比)**:
1. boxmot tracker 大轮 A/B + 上定量指标 (ocsort/botsort/occluboost/boost/strongsort)
2. Hybrid-SORT 自接 (抗遮挡+相机运动)
3. 抄 abdullahtarek 分析层 (改善指标不解决 id)
4. 放弃: 场地约束/号码 ReID/team 修 id (三条全负)

**环境**: firecrawl_search/WebSearch 当日全挂,改 gh API + README 验证,结论可靠。

---

## 2026-07-03 号码识别 6 路穷尽验证 — 彻底负结果 (task jersey-number-temporal-voting)

**起因**: 6-29 免训练号码 ReID 失效后,本次重试,赌"tracklet 时序投票"能救单帧噪声。

**Phase 0 诊断** (ocr_diagnose.py + ocr_aggregate.py): uncertainty-jnr ViT-B 对 5 个长 tracklet 逐帧 OCR,全 pred 坍缩到 "1",score<0.1。整框版偶有"id36→9/id70→25"信号,但**裁成号码区后信号消失** —— 证明整框的"信号"是模型对外观(球衣色)的伪相关,不是真认号码。

**Phase 1 多帧叠加** (multiframe_enhance.py, ECC 对齐+均值融合, 30 帧): score 不升反 uncertainty 升到 0.9996。**多帧降噪把"糊"平均得更干净,但补不出缺失的笔画信息**。

**Phase 2 单帧兜底** (enhance_ocr.py):
- 锐化 (LANCZOS+Unsharp): score 0.010,无效
- Real-ESRGAN ×4 超分: score 0.010,M3 评"像皮肤/织物纹理,看不到数字" —— AI 超分只平滑像素,补不出真实笔画

**Phase 2+ VLM** (MiniMax-M3, 走 ~/.hermes/.env 的 MINIMAX_CN_API_KEY):
- 单图: "看不清"
- 5 图同球员: 诚实承认"笔画被横向运动模糊拉成条纹,无法辨认"
- **新认知**: 号码糊不只因分辨率低,还因**运动模糊**叠加

**去模糊验证** (cv2 维纳反卷积, 水平运动核 L15/21/31): **有害**。不同核长给出"9/23/33"完全不同号码,L31 涨到"中把握猜33" —— 反卷积振铃伪影把噪声放大成假笔画轮廓,M3 顺着假象乱猜,比"看不清"更坏(虚假自信)。

**NAFNet 死磕未成**: 权重仅在 OpenXLab 需登录,HF 镜像无。但按维纳反卷积已显示"假信号骗过 VLM"的模式,NAFNet 对号码文字大概率也是"看起来清楚数字仍脑补",ROI 极低,主动放弃。

**根因双重且不可逆**: ①号码区 20-40px 分辨率不足 ②运动模糊拖影叠加。信号在原图物理性缺失,任何模型(专用OCR/AI超分/大VLM/去模糊)都补不出。

**6 路全负汇总**: 免训练OCR❌ / 多帧叠加❌ / 锐化❌ / Real-ESRGAN超分❌ / MiniMax-M3(单图/多图)❌ / 维纳去模糊❌(有害)。

**保留代码** (courtstate/experiments/jersey_number/): ocr_diagnose.py / ocr_aggregate.py / multiframe_enhance.py / enhance_ocr.py —— 可复用,换高清源或自标注微调时能直接跑。

**唯一出路 (均已排除或未试)**: 换高清视频源(用户称现实源不现实) / 自标注篮球号码微调专用OCR(760张数据卡死)。

**结论**: 号码识别在当前视频分辨率下实锤无解。转 HOTA 定量评测(需先标 300 帧 GT),把"串号"从肉眼变硬指标。


---

## 2026-07-04 YOLO-pose 可行性 + 篮球动作识别开源调研

**起因**: team_cluster 判错(同色球衣 + 框边漏手臂)反复治不了,用户提议用 YOLO-pose 关键点精准定位躯干。同时为后续动作识别铺路,调研篮球 pose/动作开源项目。

### Phase 1: pose smoke (pose_smoke.py, courtstate/experiments/hota_eval/)

抽 test3.mp4 两帧(站立 50/对抗 420),YOLOv8n-pose 预训练(零训练),画 17 关键点 + 骨架 + 躯干四边形(肩-肩-髋-髋)。发飞书。

**用户判断: "还挺准的"** —— 720p 下球员框 ~150px,YOLOv8n-pose 关键点落在肩/肘/髋/膝/踝上,可用。**结论: pose 在 720p 可用,接 team 判色零训练。**

### Phase 2: GitHub 调研(4 项目 + 2 论文)

| 项目/论文 | 架构 | 数据 | 开源 | 准确率 | 对本项目价值 |
|---|---|---|---|---|---|
| **hkair/Basketball-Action-Recognition** (⭐90) | R(2+1)D 3D-CNN (kinetics 预训练) + OpenCV CSRT tracker | SpaceJam 32K 样本(单球员 mp4+joints .npy) | ✅ 全开 | 85% | **最贴需求** — tracking+action 一条龙,3060ti 可跑,弱环(CSRT)用 occluboost 替换即升级 |
| **EITNet** (arxiv 2410.09954, 2024) | EfficientDet + I3D + TimeSformer | 自标 | ❌ 论文级 | 92% | 最准最轻(12.5M/1.2GFLOPs),但需复现,适合下一阶段参考 |
| **LittleFish-Coder/basketball-sports-ai** (⭐31) | YOLOv8 检测 + YOLOv8-pose + 自标 shot | NCKU 女篮(私有) | ✅ | - | YOLOv8 全套可抄,Roboflow 标注流程可复用 |
| **chonyy/AI-basketball-analysis** (⭐1.3k) | Faster R-CNN + **OpenPose** | COCO | ✅ | - | ⚠️ 2020 老项目,OpenPose 被 YOLOv8-pose 取代,不推荐抄 |
| **GameSense** (PMC12770396) | hierarchical spatio-temporal transformer | - | - | - | 多目标追踪+动作+战术,思路与本项目一致,论文级 |
| **STG-DB** (pmid:42373681) | 多人骨架分离 + 时序稳定 + 抗遮挡 | - | - | - | 直击痛点(遮挡/糊/多人混淆),论文级 |

### 关键结论

1. **现在接 pose 做 team 判色: 零训练**。YOLOv8n-pose 预训练够准(smoke 验证)。参考 LittleFish-Coder 的 pose_estimation 模块。

2. **动作识别三条候选路(ROI 排序)**:
   - **路 A (推荐): 抄 hkair** — R(2+1)D + SpaceJam 数据,代码数据现成,3060ti 能跑,10 类动作(Block/Pass/Run/Dribble/Shoot/Ball-in-Hand/Defence/Pick/No-Action/Walk)
   - 路 B: 复现 EITNet — 最准(92%)最轻,但无代码,工作量大
   - 路 C: YOLOv8-pose + ST-GCN — 学术主流,需自标关键点序列

3. **hkair 的坑(自述)**: off-ball 防守易误判为运球(两者都弯腰屈髋,姿态相似)。

4. **SpaceJam 数据集**: github.com/simonefrancia/SpaceJam,32K 样本含 clips(mp4) + joints(.npy),篮球单球员动作,适合直接 fine-tune。

### 阶段判断

- **当前(HOTA task)**: pose 不接,先标完 GT 跑通评测。pose 是后面动作分析的事。
- **下一阶段(动作识别)**: 走路 A(hkair),用 occluboost 替换其 CSRT 弱环。
- **远期(精细战术)**: 参考 GameSense + STG-DB 论文。

### 保留资产

- `courtstate/experiments/hota_eval/pose_smoke.py` — 单帧 pose 可视化,验证 720p 可行性
- `/tmp/hota_annot/pose_smoke_50.png`, `pose_smoke_420.png` — smoke 产物

**约束记录**:
- Constraint: 720p 下 pose 关键点虽可用,但精细动作分析(投篮角度)仍受分辨率物理限制
- Rejected: chonyy/AI-basketball-analysis — OpenPose 过时,被 YOLOv8-pose 取代
- Directive: 动作识别走 hkair 路线(R(2+1)D + SpaceJam),不现在做
- Confidence: smoke 证明 pose 可用;hkair 路线代码数据现成
- Scope-risk: 低,调研结论不影响当前 HOTA task

## 2026-07-06 — HOTA/GT300 会话上下文整理

### 当前任务

- Trellis 任务: `.trellis/tasks/07-03-hota-eval-gt300`
- 状态: `in_progress`
- 目标: 标 300 帧 player GT, 将 tracks.jsonl 转 MOT, 用 TrackEval 输出 HOTA / DetA / AssA / IDF1 / IDsw, 把 ID 串号从肉眼判断变成硬指标。
- 数据约束: `runs/cba2_occ_rec2/tracks.jsonl` + `input_video/cba_test1.mov`; 重活放 198 / `/tmp`; GT 个人产出不入仓。

### 上个会话关键进展

1. `annot_helper.py` 从单窗口升级到多短段标注辅助:
   - 新增 `ANNOT_MULTI` / `ANNOT_MULTI_GAP`。
   - 自动选择多个互不重叠窗口, 输出 `clipN_gt_draft.txt`、`clipN_tracks_window.json`、`clipN_review.mp4` 等独立产物。
   - 窗口评分加入 density penalty, 避开跳球/人群密集混战段。
   - 自检覆盖密集窗口降分、跨队重复框去重、team-aware tracks_window JSON。

2. `web_annotate.html` 支持 URL 参数自动加载:
   - `?v=` / `?video=` 直接设置视频源。
   - `?t=` / `?tracks=` 加载 tracks window JSON。
   - `?r=` / `?roster=` 加载 roster。
   - 方便在本地 server 中直接打开 clip 标注页面, 减少手动选择文件。

3. 已生成并保留多条实验资产:
   - `clip1_tracks_window.json` / `clip2_tracks_window.json` / `clip3_tracks_window.json`。
   - `keypoint_mapper.html`、`keypoint_mapper_v2.html`、`keypoint_mapper_v3.html`。
   - pose / SAM2 / player embedding / Kaliczynski heatmap / tracker fusion 相关 smoke 与实验脚本。

4. 截图上下文:
   - 用户要求重新识别 `/Users/zhangwendong/Downloads/iShot_2026-07-06_13.54.38.png` 的中场附近坐标点。
   - 该截图尺寸约 3024×1898, 用于继续 keypoint / court mapping 标注。
   - 上个会话因读取大图后上下文过载, 需要在本会话保留该事实, 避免丢失标注线索。

### 当前工作区判断

- 当前分支: `feat/rfdetr-bytetrack`
- 修改文件: `courtstate/experiments/hota_eval/annot_helper.py`, `courtstate/experiments/hota_eval/web_annotate.html`
- 新增实验文件集中在 `courtstate/experiments/hota_eval/`。
- `.codegraph/` 是本地索引/daemon 产物, 不纳入提交。

### 后续顺序

1. 先继续用多短段标注流完成 player GT 修正。
2. 再跑 `tracks_to_mot.py` / `run_eval.py` 假 GT 自检和真实 GT baseline。
3. baseline HOTA / AssA / IDF1 / IDsw 落 journal, 后续 tracker A/B 以此对照。

**约束记录**:
- Constraint: GT 不入仓; 只提交脚本、轻量配置、任务上下文。
- Directive: 当前先保上下文并提交, 不继续派发实现代理。
- Rejected: `.codegraph/daemon.pid` 等本地 codegraph 状态文件不提交。
- Confidence: 中等; transcript 过大, 结合 Trellis/memory/当前 diff 抽取了可延续上下文。
- Scope-risk: 中; `hota_eval` 新增文件很多, 属实验资产提交, 后续仍需按 Phase 2.2 做独立检查。

## court_calib: KaliCalib ch91/92 篮筐 channel 根因确认

**问题**: v2 (`kali_infer_single_v2.py`) 三分弧外端 y3/y4 外推飞出画面。

**根因** (跨 4 处源码交叉验证):
1. `data/datasets/viewds.py:223-242` — 7×13=91 平面点 (z=0) + 2 篮筐 `[157.5, FW/2, -305]` / `[FL-157.5, FW/2, -305]` (z=-305=离地 3.05m)。
2. `viewds.py:284-287` — 水平翻转时显式用索引 91/92 交换两篮筐, 锁死语义。
3. `config/train.py:35` — `weights = torch.ones((94, ...))`, 模型输出 94 通道 heatmap。
4. `kalicalib/estimateHomography.py:205` — 原版 `nbPoints = out.shape[0]-1-2`, H 拟合 loop `range(nbPoints)` **排除** ch91/92 篮筐; drawTemplateFigure line 129 `perspectiveTransform(...)[:-2]` 画线也丢。
5. 本地 `kali_infer.py:28` `COURT_PTS = FP2D[:-2]`、v2 `nbp = out.shape[0]-1-2` 沿用此缺陷。

**结论**: ch91/ch92 确为两个篮筐中心, 非他物。原版 KaliCalib 本身就在 H 拟合时丢弃篮筐 —— 三分弧 (圆心=篮筐, r=675) 失去圆心约束 → 外推飞出画面。

**修复方案** (待落 v2): ch91/92 的 peak (阈值 ≥0.5) 经 moments 质心 → 作为额外 src/dst 并入 `findHomography`, 让 RANSAC 同拟合场地+篮筐。篮筐 z=-305 非平面, 但单应性只需平面 xy `[157.5, FW/2]` / `[FL-157.5, FW/2]` (与 `get_field_points` 最后两点 xy 一致), 篮筐高度靠语义保证画面内。

**验证**: Test3 (10 帧样本) 重跑, 查三分弧端点投影是否回画面内 (`/tmp/kali_hdiag.py` 的 inside 判定)。

**约束记录**:
- Constraint: channel 语义须以源码为准, 不靠记忆/推测。
- Source: github.com/CEA-LIST/KaliCalib (官方, 15★), 文件缓存在 `/tmp/kali_{model_resnet,losses,train,estH,viewds,defaults}.py`。
- Not-tested: 未在 v2 落地; 下一步即改。
- Confidence: 高; 4 处源码闭环。

### ❌ 负结果: 篮筐点并入平面 H 拟合无效

**假设**: 把 ch91/92 篮筐质心 (peak≥0.5) 作额外 src/dst 并入 `findHomography`, 能约束三分弧圆心, 把外推的近篮筐拉回画面。

**实验**: v2 加篮筐块, 5 帧 (test3_frames) 对比改前/改后。
- 内点: 2 帧略升 (f1100 27→31, f200 26→27), f2000 反降 (17→18 但被质量门 reject), 3 帧无变化。
- 6 点投影 (f1100, 有篮筐 H vs 无篮筐 H): 近篮筐 -1175→-922 (仍飞出画面), 近弧端点同样仍飞出。**未把近篮筐拉回画面**。

**根因**: 篮筐 z=-305 不在球场平面 (z=0), 把它的平面 xy `[157.5,750]` 当共面点塞进单应性 **几何不自洽**——篮筐热力图质心对应 3D 篮筐中心的透视投影, 不是平面点投影, 存在系统偏差, RANSAC 把篮筐点判成 outlier, 约束没生效, 反而微扰 H (f2000 由 drawn 变 rejected 即证)。

**判定**: 方案"篮筐点并入平面 H" 死路, 已回退 v2。

**新方案 (方案 2, 待落地)**: 不改 H 求解, 改 **画线层**——三分弧圆心直接用模型检测的篮筐质心 (画面坐标), 不走 H 投影。规避 3D 非平面问题。`draw_court` 里 `bx_near/bx_far` 当前是球场坐标经 H 投影, 改为读 ch91/92 质心画面坐标作弧心。

**约束记录**:
- Rejected: 篮筐点并入平面 findHomography (3D 非平面致几何不自洽)。
- Confidence: 高; 6 点投影实证近篮筐未回画面。
- Next: 方案 2 改 draw_court 三分弧圆心。

### 2026-07-08 KaliCalib V2 点位模板与当前资产状态

**同步结论**:
- `courtstate/experiments/court_calib/kali_infer_single.py` 是原版/基线；`kali_infer_single_v2.py` 是当前 V2。
- V2 的 `KEY_W=510`、`FT_R=140` 只影响 `draw_court()` 的 overlay 画线层，不影响模型 heatmap 识别，也不影响 `findHomography` 的 `COURT_PTS` 输入模板。
- 若目标是把人/球点映射到二维球场坐标，应修正或筛除参与 H 的输入点，而不是只改 overlay 几何。
- Kali 模板点来自 `get_field_points()`：7 行 × 13 列 = 91 个场地平面点 `idx 0-90`；再追加 `idx 91-92` 两个篮筐点，`z=-305`。
- `COURT_PTS = get_field_points()[:-2][:, :2]`，因此 H 只使用 `0-90`，篮筐点不参与 H。
- 罚球区候选干预点初步列为 `{28,29,35,36,41,42,48,49,54,55,61,62,67,68,74,75}`。

**已生成并通过 Hermes 飞书发送**:
- `/tmp/kali_points_all/kali_all_template_points.png`
- `/tmp/kali_points_all/kali_all_template_points.csv`
- `/tmp/kali_points_all/kali_all_template_points.json`

**未完成项**:
- 实际图片预测 `idx` overlay 暂未生成。
- 原因：历史 Kali 临时资产 `/tmp/kali_env`、`/tmp/kali_pkg`、`/tmp/kali_repo_models/model_test.pth`、`/tmp/kali_single_orig` 已被清理；当前深度查找 `/Users/zhangwendong`、`/tmp`、`/opt`、`/var/tmp` 未找到 `kalicalib/model_resnet.py` 或 `model_test.pth`。
- 历史记忆显示之前可用路径为 `/tmp/kali_pkg` 和 `/tmp/kali_repo_models/model_test.pth`。

**【2026-07-08 23:46 纠正】上条"资产已清理"判定错误，实测仍在**：
- `/tmp/kali_env`（venv，torch 2.12.1+torchvision 0.27.1）✅ 在
- `/tmp/kali_pkg`（含 `kalicalib/model_resnet.py`、`estimateHomography.py` 等）✅ 在
- `/tmp/kali_repo_models/model_test.pth`（58 MB 权重）✅ 在
- `/tmp/kali_single_orig/`（原版单图输出）❌ 确已清理，但**非关键资产**——脚本可随时重跑生成
- 实测：原版 `kali_infer_single.py` 跑 `~/Downloads/iShot_2026-07-06_13.54.38.png` 成功，kp=53 H=OK，输出 `/tmp/kali_single_orig/`（已重生成）
- 结论：上条"找不到 model_test.pth / kalicalib 包"为误判（可能为早期时间点快照或查找路径不对），实际资产齐全，方案 2 可直接落地。obs 3689（claude-mem）同步判定为错误，但因 `observation_add` 需 server runtime 无法回写纠正，以本条 journal 为准。

**同步限制**:
- `claude-mem` 当前是 worker runtime，`observation_add` 被拒绝：`requires CLAUDE_MEM_RUNTIME=server`。
- 本条已先写入 Trellis journal，作为项目内持久记录。

## 2026-07-09 19:04 — Kali 原版 H 10 帧战术板验证 + 后续 tracks_court 接入

**用户目标**:
- 不是只做战术板可视化，而是为后续两件事打底：
  1. 用球员脚底二维坐标位移、速度、pose 关节活动作为追踪特征，缓解遮挡/交叉/同队球衣相似导致的 ID 串号。
  2. 用二维球场坐标支撑战术分析，把横向/纵向移动速度和跑位轨迹呈现在战术图上。

**当前结论**:
- 用户视觉判断：Kali 原版 H 比 far-only / weighted / hybrid 实验更稳定，先以原版为后续接入基线。
- 已将 `courtstate/experiments/court_calib/kali_tactics_demo.py` 的 H 求解临时换回原版逻辑：全部关键点参与，`cv2.findHomography(..., cv2.RANSAC, 35.0, maxIters=2000)`。
- 已对 `/tmp/cba_multi` 前 10 帧生成原版战术板效果图：`/tmp/kali_tactics_original_10/`。
- 已生成总览图：`/tmp/kali_tactics_original_10/original_10_contact_sheet.jpg`。
- 已通过 Hermes 飞书发送总览图，随后按用户要求逐帧单独发送 10 张图：`f50/f100/f200/f300/f400/f500/f600/f700/f800/f900_tactics.jpg`。

**重要限制**:
- 当前 `kali_tactics_demo.py` 仍使用脚本内 `mock_tracks`，不是 RF-DETR/ByteTrack 真实 tracks。
- JSON 里的“场内/场外”统计只反映 mock 点投影，不代表真实球员定位质量。

**建议下一步**:
- 不先改 tracker 主链路。
- 新增独立增强层：输入旧 `tracks.jsonl` + 视频帧 + Kali H，输出 `tracks_court.jsonl`。
- 增强字段建议：`foot_px`（bbox 底边中心）、`court_xy`（球场 cm）、`vx_cms`、`vy_cms`、`speed_cms`、`team`、`pose_quality`。
- 再渲染全程二维战术板轨迹图，用真实 tracks 验证脚底轨迹是否稳定。

**提交状态**:
- 本条已写入 Trellis journal。
- Git 尚未干净：`.codegraph/`、多个 `courtstate/experiments/court_calib/kali_*.py`、`start-fresh-session.sh` 仍是未提交/未跟踪状态。
- 后续接正式实现前，建议先整理并提交实验资产快照，避免上下文丢失。

## 2026-07-09 — pose 关节活动特征抽取（task 07-09-pose-joint-feature-extract）

**脚本**：`courtstate/experiments/hota_eval/pose_feature_extract.py`

输入 tracks + 视频，YOLOv8-pose 抽 9 角度 + torso crop HSV/LAB + pose_quality，输出独立 `tracks_pose.jsonl`（不动主 tracks、不改 TrackRecord）。

**9 角度**：左/右肘、左/右膝（关节角）、躯干朝向、躯干-上臂/大腿夹角左右共 4 个。

**环境关键决策**：
- bb_venv torch `2.12.1+cu130` 需 driver≥545，198 实际 535（CUDA 12.2）→ `torch.cuda.is_available()=False`，全程 CPU。
- 扫 198 所有 python 环境，现成可用的：`sam3_venv`（torch 2.5.1+cu121 + ultralytics 8.4.87，GPU True）。
- 复用 sam3_venv，不新建环境、不动 bb_venv。

**实测（clip1/clip2，198 GPU）**：
| clip | n+CPU 基线 | s+GPU+小目标放大 |
|------|-----------|-----------------|
| clip1 | 74.1% (706/953) | **98.4%** (938/953) |
| clip2 | - | **98.0%** (926/945) |

- 小目标放大（PFE_SMALL=120，框短边<120 则 crop×1.5 单独跑 pose）救回 clip1 92 框。
- 原全程红框小目标 id95（14%→97%）、id313（15%→90%）。
- 角度时序方差证实特征区分度：id290 肘角 std 28°、id66 肘角 std 38°（活跃），id311 std 13°（静态）。

**review mp4**：绿骨架+黄关键点+框标注 id/quality/左肘角/左膝角，已发飞书。

**提交**：b410c35（脚本 + task PRD），未 push。

**约束记录**：
- Constraint: 独立 jsonl 不改 TrackRecord；路径全走 env 不硬编码 `/Users/`。
- Rejected: bb_venv 降 torch 风险高 → 复用 sam3_venv；bb_venv 装 cu121 → 不动现有环境。
- Directive: 只产特征不消费；坐标投影/战术板轨迹、ID 串号检测另开 task。
- Confidence: 高，self-check + 两段实测验证。
- Scope-risk: 低，experiments 资产不进稳定 consumers 路径。

**下一步候选**：
1. ID 串号检测（用 pose 特征向量比对相邻 tracklet，原始动机）。
2. 坐标投影（Kali H → court_xy，战术板轨迹）。


## Session 2: pose 关节活动特征抽取脚本（s-pose+GPU+小目标放大，98%命中）

**Date**: 2026-07-09
**Task**: pose 关节活动特征抽取脚本（s-pose+GPU+小目标放大，98%命中）
**Branch**: `feat/rfdetr-bytetrack`

### Summary

新增 pose_feature_extract.py：YOLOv8-pose 抽 9 角度+torso crop+pose_quality，输出独立 tracks_pose.jsonl。复用 198 sam3_venv(cu121 GPU)，s 模型+小目标放大实测 clip1/clip2 命中 98.0-98.4%（n+CPU 基线 74.1%）。原全程红框小目标 id95/313 救回。不碰坐标投影/ID 串号检测（另开 task）。

### Main Changes

(Add details)

### Git Commits

| Hash | Message |
|------|---------|
| `b410c35` | (see git log) |
| `f1ab51e` | (see git log) |

### Testing

- [OK] (Add test results)

### Status

[OK] **Completed**

### Next Steps

- None - task complete

## 2026-07-09 — pose 特征区分度评估（task 07-09-pose-feature-discrim-eval）

**脚本**：`courtstate/experiments/hota_eval/pose_feature_discrim.py`（circular mean 角度 + z-score 颜色，队内/跨队拆分）。

**目的**：量化 pose 特征能否区分不同球员，决定 ID 串号检测可行性，避免重蹈 team_cluster/号码ReID 覆辙。

**实测 clip1+clip2（34 id）**：

| 指标 | 值 | 含义 |
|------|-----|------|
| 整体区分度 P50 | 3.49× | 跨人 vs 同人（颜色主导） |
| 纯角度区分度 P50 | **1.46×** | 剥离颜色后弱 |
| 队内（同色球衣）区分度 P50 | 2.18× | 同队分人核心指标 |
| 颜色贡献 | 87.3% | 区分靠球衣色 |
| 角度贡献 | 8.9% | pose 几何贡献小 |

**决定性发现**：队内 pose 角度距离 P50=0.325 ≈ 跨队 0.319 —— pose 几何对「区分不同人」无独立贡献。

**对 ID 串号检测的判断**：
1. pose 角度救不了同队相似球员串号（几何=不合格身份特征），与 team_cluster 颜色聚类问题同类。
2. 颜色部分与 team_cluster 重叠，但 torso crop（肩-髋四点）比整框抓色精准，可能误判更低（待对照）。
3. 角度真正价值在动作状态（方差分析 id290 肘角 std 28°），适合投篮/运球识别，不适合 ReID。

**下一步建议**：
- ID 串号检测不建议单独立项（只能靠颜色，与 team_cluster 同质）。
- pose 角度价值转向动作识别。
- 球员追踪增强的真正杠杆 = 坐标投影（脚底位移/速度），非 pose。

**提交**：8542282（脚本 + PRD 结论）。

**约束记录**：
- Constraint: 纯分析脚本，不改 CV 主链路、不产新 jsonl。
- Rejected: ID 串号检测单独立项（pose 角度区分度不足，颜色与 team_cluster 同质）。
- Directive: pose 角度价值转向动作识别；球员追踪增强走坐标投影。
- Confidence: 高，circular 统计 + 队内/跨队双口径验证。
- Scope-risk: 低，评估脚本不影响其他流程。


## Session 3: pose 特征区分度评估（ID 串号可行性）

**Date**: 2026-07-09
**Task**: pose 特征区分度评估（ID 串号可行性）
**Branch**: `feat/rfdetr-bytetrack`

### Summary

pose_feature_discrim.py 评估区分度：整体3.49×但纯角度仅1.46×，队内角度≈跨队→pose几何无独立区分贡献，87%靠颜色。结论：角度救不了同队串号，价值转向动作识别。ID串号检测不建议立项，球员追踪增强走坐标投影。

### Main Changes

(Add details)

### Git Commits

| Hash | Message |
|------|---------|
| `8542282` | (see git log) |
| `03fe756` | (see git log) |

### Testing

- [OK] (Add test results)

### Status

[OK] **Completed**

### Next Steps

- None - task complete

## 2026-07-09 — Kali H 真实轨迹稳定性验证（task 07-09-kali-h-trace-stability）

**脚本**：`courtstate/experiments/court_calib/kali_trace_stability.py`

逐帧算 Kali H（原版 RANSAC 35px），真实 tracker 脚底投战术板画跨帧轨迹，量化稳定性。

### 核心结论：H 稳，可进 tracks_court

| 指标 | 值 | 对比 |
|------|-----|------|
| H 成功率 | **100%** | CourtDetector 60%帧飞 |
| 场内率 | 93% | — |
| 长命场内 id 抖动 median | **23cm** | 真实步幅水平 |

**修正旧认知**：journal 2026-06-29「H 抖动 0.95-15 不稳」结论错了——混入出框外推失败案例。实际 H 本身稳，长命场内 id（65/308/314/66/95）轨迹可信。

### 抖动长尾来源（非 H 问题）

- 短命 id（3-4帧，284/98/315）：出框外推飞（893-1333cm），预期。
- 偶发 max（100-400cm）：单帧 H 抖。
→ tracks_court 前加 H 平滑 + 异常剔除。

### 脚底取法对比（用户质疑驱动，三种实测）

| 取法 | 抖动 median | mean |
|------|-----------|------|
| **框底边中心 (cx,y2)** | **23cm** | 82cm |
| 脚踝中点 (ankle_x,ankle_y) | 45cm | 99cm |
| 融合 (ankle_x,y2) | 23cm | 83cm |

**关键发现**：脚踝 y 偏高框高 16%（稳定），两脚踝独立抖动放大中点抖动 → 脚踝 y 不可用。
默认采用**框底边中心（最稳）**，脚踝 x 横向校正留 tracks_court。

### 资产持久化

- Kali pkg+model(58MB) 固化到 198 `~/kali_assets/`（/tmp 被清过一次，不再放 /tmp）。
- `pose_feature_extract.py` 加 keypoints dump（17 点坐标，供脚底/动作复用）。
- sam3_venv（torch 2.5.1+cu121）跑 Kali + pose，GPU。

### 飞书发图记录

- hermes venv(python3.13) SSL 坏（SSLV3_ALERT_BAD_RECORD_MAC），改用 curl 直连飞书 API 发图。
- 脚本：/tmp/feishu_send3.sh（images 端点，绕开坏 venv）。

**约束记录**：
- Constraint: 纯验证脚本，不改 CV 主链路、不产新 jsonl。
- Directive: 脚底默认框底边中心；tracks_court 加 H 平滑+异常剔除+可选脚踝横向校正。
- Confidence: 高，H 100% + 三种脚底双口径验证。
- Scope-risk: 低。
- Next: tracks_court.jsonl 实现（新 task）。


## Session 4: Kali H 真实轨迹稳定性验证（H 稳，可进 tracks_court）

**Date**: 2026-07-10
**Task**: Kali H 真实轨迹稳定性验证（H 稳，可进 tracks_court）
**Branch**: `feat/rfdetr-bytetrack`

### Summary

kali_trace_stability.py 验证：H成功率100%(CourtDetector 60%飞)，长命场内id抖动median 23cm=稳。脚底三种取法对比：框底边中心(23cm)最稳，脚踝y偏高框高16%不可用。默认框底边。Kali资产固化198 ~/kali_assets。pose脚本加keypoints dump。可进tracks_court.jsonl。

### Main Changes

(Add details)

### Git Commits

| Hash | Message |
|------|---------|
| `e1b0824` | (see git log) |
| `4a404dd` | (see git log) |

### Testing

- [OK] (Add test results)

### Status

[OK] **Completed**

### Next Steps

- None - task complete

## 2026-07-10 — Phase A HOTA baseline closure（task 07-03-hota-eval-gt300，父 07-10-cba-production-tracking-roadmap）

roadmap 首个子任务，建评测事实。**代理 trellis-implement 执行，停在 needs_human。**

### 核心结论：A 未过 gate，卡人工 GT 身份抽检

当前 GT = tracker predictions 预标注（身份同源）→ 评测必然全满分，无判别力。脚本/sanity 全绿，拦路是 PRD R2.1「人工只做修正」未执行。**不能解锁 B（07-10-sports-tracker-ab）。**

### baseline 指标（GT=pred 自测，无意义）

| seq | HOTA | DetA | AssA | IDF1 | IDsw |
|-----|------|------|------|------|------|
| clip1/2/3 + combined | 100 | 100 | 100 | 100 | 0* |

`*` 同源，真基线等人工修正 GT 后重跑 `run_eval.py`。

### 三 clip 数据核对

| clip | 源帧范围 | 帧数 | id 数 | team |
|------|---------|------|-------|------|
| clip1 | 1038–1137 | 100 | 16 | A/B 全 |
| clip2 | 384–483 | 100 | 27 | — |
| clip3 | 1918–2017 | 100 | 23 | — |

### 失败事件分类（基于预标注 tracks 自身异常，32 件）

| taxonomy | type | 数 | 说明 |
|----------|------|----|------|
| identity_switch_or_reacquire | gap_resurrect | 21 | 同 id 中断>5帧重现，疑似身份丢失+重分配 |
| spurious_or_id_walk | short_lived | 8 | id 存活<5帧，疑似误检/ID游走 |
| reassociation_burst | id_explosion | 3 | 单帧涌现>3新 id，重关联失败 |

代表性失败帧（src frame_idx）：clip1 1038/1048/1096/1118/1119/1126/1134；clip2 384/412/425/436/446/454/469；clip3 1918/1934/1945/1951/1977。

### 代码变更

- 改 `courtstate/experiments/hota_eval/run_eval.py`：env 驱动 `EVAL_SEQNAME`、吃 TrackEval 原生布局、`PLOT_CURVES:False` 绕 198 缺 matplotlib。
- 新建 `courtstate/experiments/hota_eval/build_eval_seqs.py`：tracks_window.json → MOT per-clip + combined + manifest。
- fake-GT sanity 通过：pred 当 GT 跑出满分 IDsw=0，证脚本无 bug。

### 产物（/tmp，不入仓）

- GT：`/tmp/cba_tracking_cycle/gt/v1/{clip1,clip2,clip3,combined}/gt/gt.txt` + `manifest.json`（`reviewer=""` 待签）
- tracks：`/tmp/cba_tracking_cycle/gt/v1/trackers/cba2_occ_rec2/data/{clip1,clip2,clip3,combined}.txt`
- eval：`/tmp/cba_tracking_cycle/eval/combined.json`（198）
- 源（198）：`runs/cba2_occ_rec2/tracks.jsonl` md5 `29e937beb990b052134f774eb695f740`；`input_video/cba_test1.mov` md5 `80ea18a1eebce3b37babe3537f1a4621`

### 阻塞与未验证项

- **blocker**：缺人工 GT。非脚本/环境问题。
- matplotlib 缺失（198）—— `PLOT_CURVES:False` 绕过，指标正常。
- precision/recall/IDsw 在 GT=pred 时为 null，run_eval 补提取逻辑等真 GT 落地再加（ponytail）。

### 并行：Build-vs-Buy 研究完成（task 07-10-build-vs-buy-assessment）

`docs/research/2026-07-10-build-vs-buy.md`。8 供应商矩阵，**无 POC 候选**。仅 Stats Perform AutoStats 一个 unknown（声称从 broadcast 视频提取篮球 tracking，但无 API/定价/CBA 证据，需授权后询价，15 题问卷草稿不发送）。PlaySight/Hudl Focus/SportVU 依赖场馆硬件，归联盟/场馆级替代。不阻塞主线。

**约束记录**：
- Constraint: 串行——A 不过 gate 不开 B；实现任务同时只一个在跑；研究可与 A/B 并行。
- Directive: 身份真值必须人工抽检，不交代理；GT/产物不入仓，脚本入仓。
- Confidence: 高（脚本/sanity 全绿，失败分类 32 件可追溯）。
- Scope-risk: 低（仅建评测，未碰 tracker/检测）。
- Next: 人工抽检清单 18 可疑 id → 改 gt.txt obj_id → 签 reviewer → 重跑 run_eval.py 出真 baseline → 解锁 B。


## Session 5: Phase A HOTA baseline closure（A 未过 gate，卡人工 GT）

**Date**: 2026-07-10
**Task**: 07-03-hota-eval-gt300（父 07-10-cba-production-tracking-roadmap）
**Branch**: `feat/rfdetr-bytetrack`

### Summary

trellis-implement 代理推进 Phase A：self-check pass、3 clip 数据核对（clip1 100帧16id/clip2 27id/clip3 23id）、build_eval_seqs.py 生成 MOT 序列+manifest、fake-GT sanity 通过（脚本无 bug）、run_eval.py 修好（env 驱动+绕 matplotlib）、失败事件分类 32 件（gap_resurrect 21/short_lived 8/id_explosion 3）+20 失败帧。但 GT=tracker predictions 同源 → 评测全满分无判别力，A 未过 gate。并行 Build-vs-Buy 研究完成，无 POC 候选，仅 AutoStats unknown。

### Main Changes

- 改 `courtstate/experiments/hota_eval/run_eval.py`（env 驱动 EVAL_SEQNAME、PLOT_CURVES:False）
- 新建 `courtstate/experiments/hota_eval/build_eval_seqs.py`（tracks→MOT per-clip+combined+manifest）
- 新建 `docs/research/2026-07-10-build-vs-buy.md`（8 供应商矩阵）

### Git Commits

| Hash | Message |
|------|---------|
| (待 commit) | Phase A 脚本 + build-vs-buy 研究，代理未 commit |

### Testing

- [OK] ANNOT_SELFTEST=1 annot_helper.py self-check passed
- [OK] fake-GT sanity：pred 当 GT → 满分 IDsw=0，证脚本无 bug
- [BLOCKER] 真 GT 身份未人工抽检，baseline 无判别力

### Status

[BLOCKER] **A 未过 gate — 卡人工 GT 身份抽检**

### Next Steps

- 人工抽检 18 可疑 id（clip1: 66,68,82,98,284,313,314 / clip2: 5,55,241,244,248,274 / clip3: 191,219,220,227,305,333）→ 改 gt.txt obj_id → 签 reviewer → 重跑 run_eval.py
- 真 baseline 落盘 → 解锁 B（07-10-sports-tracker-ab）
- 代码 commit（批量，不 push）

## 2026-07-10 — Phase A GT 修正与正式 baseline（task 07-03-hota-eval-gt300）

### 核心结论：采用 `v1_cleanmerge` 作为 Phase A baseline

用户人工审查 gap/merge 对比图后，清理非球员并确认干净 identity 归并。`v1_cleanmerge` 作为正式 Phase A baseline；`v1_noisymerge` 只作为 sensitivity set，不用于 B 阶段 promotion gate 主表。

### GT 修正流程

1. 修复 `clip{1,2,3}_clip_clean.mp4` 的 mp4 edit-list 时间戳偏移：重编为 `start_time=0.000000`、100 帧，解决浏览器框/视频错位。
2. 生成 gap 对比图、精确帧复核图、全 track 接触印片、merge 候选图。
3. 用户人工确认非球员并清 GT：
   - clip1: drop 98, 284, 315
   - clip2: drop 38, 244, 286
   - clip3: drop 191, 221, 305
   - GT 2725 → 2639 行；predictions 不动，非球员输出按 FP 计入 tracker 缺陷。
4. 用户人工确认 clean identity 归并：
   - clip2: 49→243, 55→270, 50→47
   - clip3: 219→204, 356→215
5. noisy identity 归并只作 sensitivity：
   - clip2: 275→274
   - clip3: 353→182, 220→210, 227→223, 228→223
   - 去重：clip3 frame 99 / combined frame 299 同帧 id=223 重复，保留面积更大框，删 1 行。

### Combined 指标对比

| GT 版本 | 含义 | HOTA | DetA | AssA | IDF1 | IDsw | MOTA | Precision | Recall |
|---------|------|------|------|------|------|------|------|-----------|--------|
| `v1` | 只清非球员，不改 identity | 98.41 | 96.84 | 100.00 | 98.40 | 0/null | 96.74 | 96.84 | 100 |
| `v1_cleanmerge` | 干净归并 5 组（正式 baseline） | **95.61** | **96.84** | **94.39** | **94.18** | **5** | **96.55** | **96.84** | **100** |
| `v1_noisymerge` | clean + noisy 归并（sensitivity） | 93.99 | 96.81 | 91.25 | 92.11 | 10 | 96.32 | 96.81 | 100 |

### 产物路径

- 正式 GT：`/tmp/cba_tracking_cycle/gt/v1_cleanmerge/`
- sensitivity GT：`/tmp/cba_tracking_cycle/gt/v1_noisymerge/`
- metrics：`/tmp/cba_tracking_cycle/eval/v1_cleanmerge_combined.json`、`/tmp/cba_tracking_cycle/eval/v1_noisymerge_combined.json`
- 对比图：`/tmp/cba_tracking_cycle/gap_review/{clip*,recheck,align,contact,merges}/`

### Phase A Gate

[OK] **条件通过**。理由：
- fake-GT sanity 已过，评测脚本可用。
- GT 已经人工清非球员并确认干净 identity 归并。
- 正式 baseline 有 combined 指标和 IDsw=5，可用于 B 阶段 tracker A/B。
- 限制：仅 3 个 100 帧 screening clips；noisy GT 不用于主 gate，只用于敏感性复核。

**约束记录**：
- Constraint: B 阶段必须固定 `v1_cleanmerge` GT、同一检测缓存、同一帧范围；不得再为候选调 GT。
- Directive: `v1_cleanmerge` 是 Phase B promotion gate 主 baseline；`v1_noisymerge` 只做鲁棒性复核。
- Confidence: 中高（人工确认关键归并，仍是小样本）。
- Scope-risk: 中（GT 仍非全量逐人精修，但足够 screening）。
- Next: 开 B（07-10-sports-tracker-ab）：先生成固定 `detections.jsonl` + checksum，再重跑 OccluBoost baseline 对齐 `v1_cleanmerge`。

## 2026-07-10 — Phase B 启动：固定检测缓存（task 07-10-sports-tracker-ab）

### 核心结论：detection cache 固定完成

用 RF-DETR + sam3_venv (torch 2.5.1+cu121) 在 198 GPU 跑完 3 clip，输出 `detections.jsonl`，无 tracker id，作为 B 阶段所有候选 tracker 的同口径输入。

### 关键修正

1. `rfdetr_botsort_run.py` 的 `VISION_NO_TRACK=1` 分支会丢 player/referee 检测（只写 ball passthrough），不能直接当 detection cache。
2. 新增 `courtstate/experiments/hota_eval/dump_detections.py`：输出 `detections.jsonl`，schema `{frame_idx, cls, x1, y1, x2, y2, score}`，禁止 `obj_id`/`track_id`，`DET_SELFTEST=1` schema self-check 通过。
3. 198 `bb_venv` torch 2.12.1+cu130 与 driver（535/CUDA 12.2 能力）不匹配 → `cuda.is_available()=False`。改用 `sam3_venv`（torch 2.5.1+cu121，CUDA 可用）跑 RF-DETR。
4. `HFRFDetrDetector` 加 `VISION_DEVICE` env override（cpu/cuda），GPU 路径仍走 half；不动 bb_venv 核心包。

### detection cache 校验

| clip | rows | sha256 | cls 分布 |
|------|------|--------|---------|
| clip1 | 1564 | 8c297b83e460b7c6801b4818e68818e9172a993008af13e6dd66e32d3ca3585d | player 1025 / referee 367 / ball 172 |
| clip2 | 1558 | ab17cb53af096c854f86799922d756ad650676ff36f834820d098f93758d206d | player 1160 / referee 263 / ball 135 |
| clip3 | 1553 | 6b046d128cdc0540c0a4f6c88160579c41db9f4556cd5bda9c2251c5695db663 | player 1046 / referee 328 / ball 179 |

- 无 obj_id/track_id，bbox/score 全合法，schema 违规 0。
- 产物：198 `/tmp/cba_tracking_cycle/detections/`（含 SHA256SUMS.txt），已 rsync 回本机。

### 远端执行教训

- 198 重启后 SSH 出现 `System is booting up (pam_nologin)`，需等 boot 完。
- 长 SSH 会话会被 198 断开（`Connection closed by remote host`）。重活必须 nohup 本地后台 + 短 SSH 轮询 DONE/FAILED 文件。
- sync-to-198 排除 `*.mp4`，clip3 需单独 rsync。

**约束记录**：
- Constraint: B 阶段所有 tracker 候选用同一 `detections.jsonl`（sha256 固定），不得换检测器/帧范围/GT。
- Directive: 198 GPU 重活走 sam3_venv；bb_venv driver 不匹配，不升级核心包。
- Confidence: 高（schema self-check + sha256 双端一致 + GPU CUDA 可用确认）。
- Scope-risk: 低（仅检测缓存，未碰追踪）。
- Next: 写 detections.jsonl → boxmot tracker → tracks.jsonl adapter，先重跑 OccluBoost baseline 再接 OC-SORT。

## 2026-07-10 — Phase B 第一轮：occluboost vs ocsort（detection 固定，真 GT 口径）

### 核心结论

OC-SORT 未过 promotion gate（no-winner）。同时验证 A 阶段 95.61 是同源虚高——真 GT 口径下 occluboost combined HOTA 仅 49.55、AssA 29.85、IDsw 51。

### A/B adapter

新增 `run_tracker_on_detections.py`（detections.jsonl → boxmot → tracks.jsonl）和 `eval_tracker_ab.py`（player-only 转 MOT，对齐 v1_cleanmerge GT）。
修 `run_eval.py` 空行导致 max_frame 解析崩溃（line 73 跳空行）。

### 指标（player-only，对齐 v1_cleanmerge GT）

| tracker | seq | HOTA | DetA | AssA | IDF1 | IDsw | Prec | Rec |
|---------|-----|------|------|------|------|------|------|-----|
| occluboost | clip1 | 82.27 | 88.47 | 76.53 | 85.61 | 12 | 96.87 | 95.12 |
| occluboost | clip2 | 67.91 | 80.46 | 57.42 | 70.15 | 24 | 90.59 | 91.97 |
| occluboost | clip3 | 68.96 | 78.00 | 61.09 | 69.52 | 15 | 85.68 | 94.97 |
| occluboost | combined | 49.55 | 82.38 | 29.85 | 43.14 | 51 | 91.18 | 93.97 |
| ocsort | clip1 | 71.15 | 83.21 | 61.00 | 75.52 | 20 | 96.00 | 94.06 |
| ocsort | clip2 | 62.25 | 74.74 | 51.98 | 61.34 | 30 | 85.80 | 92.51 |
| ocsort | clip3 | 61.16 | 70.76 | 52.96 | 62.83 | 29 | 81.81 | 92.26 |
| ocsort | combined | 47.12 | 76.25 | 29.23 | 44.05 | 79 | 87.93 | 92.99 |

### gate 判定（vs occluboost baseline）

- ocsort AssA 29.23 vs 29.85：无提升（gate 要 +3pp）
- ocsort IDsw 79 vs 51：反升 55%（gate 要降 25%）
- **ocsort no-winner**

### 口径说明

- combined AssA 29.85 远低于 per-clip（57–77）：3 clip 拼单序列，tracker 每 clip 重置 id，combined 评测时跨 clip 同 id 撞车，IDsw 被放大。**per-clip 是同口径真值**，combined 仅参考。
- A 阶段 95.61 是 tracks 自评（同源）必然虚高；B 的 49.55 才是真水平。

**约束记录**：
- Constraint: 固定 detections.jsonl（sha256 不变）+ v1_cleanmerge GT，所有候选同口径。
- Directive: promotion gate 看 per-clip；combined 仅参考跨 clip 行为。
- Confidence: 高（detection sha256 双端一致，3 clip 双 tracker 全跑通）。
- Scope-risk: 中（仅 3 screening clip，非整场）。
- Next: 试 boxmot 内 bytetrack/deepocsort/strongsort/sfsort；MixSort 不在 boxmot 19.0.0，Deep-EIoU 许可证不明仅研究。

## 2026-07-10 — Phase B 收口：5 候选 no-winner，OccluBoost 保留（task 07-10-sports-tracker-ab）

### 核心结论

5 候选（ocsort/bytetrack/deepocsort/strongsort/sfsort）在固定 detection cache + v1_cleanmerge GT 下无稳定过 gate 者。**OccluBoost 保留为主路**。B 收口，进 C/D（场地投影 + team 是 D 才做）。

### 全 6 tracker 指标（combined，参考）

| tracker | HOTA | AssA | IDF1 | IDsw |
|---------|------|------|------|------|
| occluboost | 49.55 | 29.85 | 43.14 | 51 |
| sfsort | 52.92 | 36.66 | 53.57 | 64 |
| deepocsort | 48.69 | 31.20 | 48.03 | 85 |
| strongsort | 48.06 | 30.99 | 46.16 | 56 |
| ocsort | 47.12 | 29.23 | 44.05 | 79 |
| bytetrack | 44.68 | 28.26 | 41.68 | 43 |

### gate 判定

sfsort combined 领先是跨 clip 拼接 artifact。per-clip AssA：sfsort −7.86 / +0.09 / −12.55，无 +3pp。所有候选 no-winner。

### 人工复核

occluboost vs sfsort h2h overlay 3 clip：occ 遮挡后重现保号粘性更好，sfsort 断号略多。与指标一致。

### 未跑候选

MixSort（不在 boxmot，需自接）、Deep-EIoU（许可证不明，仅研究）。

### 关键发现

1. A 阶段 95.61 是同源虚高，B 真 GT 口径 occ combined HOTA 仅 49.55 / AssA 29.85 / IDsw 51——这是后续优化真基线。
2. combined IDsw 被跨 clip 拼接放大，promotion gate 看 per-clip。
3. ReID 候选（deepocsort/strongsort）需 TRACK_REID=1，osnet 篮球增益有限。
4. 纯 bbox tracking 已瓶颈，身份靠 roadmap C/D（场地投影 + team）。

### Deliverable

`docs/research/2026-07-10-sports-tracker-ab.md` + experiments adapter（run_tracker_on_detections.py / eval_tracker_ab.py）。

**约束记录**：
- Constraint: 后续优化基线用 B 真 GT 口径 occ HOTA 49.55/AssA 29.85/IDsw 51，不用 A 同源 95.61。
- Rejected: 不采纳 sfsort combined 领先（跨 clip artifact）。
- Directive: occluboost 保留主路；场地投影 + team 进 C/D。
- Confidence: 高（detection sha256 固定 + GT 固定 + 6 tracker 同口径 + 人工复核一致）。
- Scope-risk: 中（3 screening clip，非整场）。
- Next: finish B task → 规划 C（shot/tracklet 契约）→ D（离线全局关联 + Kali court projection + team）。

## 2026-07-11 — Phase C：切镜检测 + live 分类（task 07-10-shot-tracklet-contract）

### 核心结论：shots.jsonl 过 cut gate

两步法（PySceneDetect ContentDetector + RF-DETR player 数分类）精准切出 3 段 live 比赛段，边界 {488, 904, 1410, 2101} 完全匹配人工 GT。precision/recall = 1.0，过 prd 0.95 gate。

### 设计：两步法（非阈值硬压）

关键发现：ContentDetector 单阈值压不掉 FP——特写↔特写画面变化幅度与比赛↔特写一样大。强行提阈值先漏真 cut。

正解：
1. ContentDetector 找全部视觉 cut（recall 100%，thr=27，min_scene_len=15）
2. 每 shot 算 RF-DETR player_mean，≥8 = live，<8 = nonlive
3. 合并相邻同类 shot（连续 nonlive 段内 FP cut 被吸收，不重置 ID）

### cba_test3.mp4 结果

| shot | 帧 | 秒 | kind | player_mean |
|------|----|----|------|-------------|
| 0 | 0–24 | 0–1.0s | nonlive | 1.36 |
| 1 | 25–488 | 1.0–19.5s | **live** | 11.28 |
| 2 | 489–904 | 19.6–36.2s | nonlive | 1.01 |
| 3 | 905–1410 | 36.2–56.4s | **live** | 11.24 |
| 4 | 1411–1607 | 56.4–64.3s | nonlive | 1.90 |
| 5 | 1608–2101 | 64.3–84.0s | **live** | 9.49 |
| 6 | 2102–2132 | 84.1–85.3s | nonlive | 3.77 |

### cut GT 语义重定义

用户人工标视觉 cut {488, 588, 767}（hard cut / 比赛↔特写）。
重定义为 tracker 语义：**cut GT = live 段边界 {488, 904, 1410, 2101}**。
理由：tracker 只在 live 段追球员；nonlive 段内 cut（588/767 在特写段内）对 tracker 无意义。
488 命中，588/767 落 nonlive 段被吸收。用户确认。

### 产物

- `courtstate/experiments/hota_eval/detect_shots.py`（shot detection + live 分类 + 合并）
- `/tmp/cba_c/shots.jsonl`（7 shot）
- `/tmp/cba_c/det/cba_test3_detections.jsonl`（sha256 f1909ff78c0d41960daa5e5774887135582de562c8c56893de51ca5a305f704b）
- cut 边界帧接触印片：`/tmp/cba_c/cut_boundaries_contact.png`、`fp_contact.png`

### 飞书发图

hermes venv SSL 仍坏。改 curl + `--http1.1` 直连飞书 API（HTTP/2 body 在本机被吞，强制 1.1 解决）。凭证 `~/.hermes/.env`，channel `oc_525e8a779cead7b8708e0b42829c956a`。

**约束记录**：
- Constraint: shot 契约 start/end 含端点、不重叠、覆盖全片；shot_id 从 0 连续；tracklet_id 仅 shot 内唯一，全局引用用 (shot_id, tracklet_id)。
- Directive: tracker 只在 live shot 内跑；live 边界强制重置 ID；nonlive 段跳过。
- Confidence: 高（cut precision/recall=1.0，3 live 段用户确认）。
- Scope-risk: 低（单视频，但方法通用）。
- Next: per-shot tracker 重置逻辑 → tracklets.jsonl；schema/round-trip/edge 测试。

## 2026-07-11 — Phase C：tracklets 契约 + 测试 + 收口（task 07-10-shot-tracklet-contract）

### 核心结论：shots/tracklets 契约成立，C 收口

per-shot tracker（每 live shot 独立 tracker + 独立 id 空间，切镜后 ID 必重置）跑通。契约测试 schema/round-trip/edge 全过。cut P/R=1.0。

### 实现

- `run_tracklets_per_shot.py`：读 shots.jsonl，每 live shot 新建 tracker + ShotIdSpace，非 live 段跳过。输出 tracklets.jsonl（shot_id/tracklet_id/frame_idx/obj_id/bbox/score + null team/court）。
- `test_shot_tracklet_contract.py`：含端点不重叠覆盖全片、shot_id 连续、tracklet_id 从 1 起、跨 shot 不延续、首帧/末帧/相邻 cuts/空检测 shot。

### cba_test3 结果

3 live shot，12170 行 tracklet，每 shot id 从 1 起（shot1: 1–80, shot3: 1–74, shot5: 1–73）。跨 shot id1 = frame 25 vs frame 906（不同人）。

### 未解尾巴

- tracklet 偏多（70–80/shot）：曾误判 occluboost 在 sam3_venv (boxmot 19.0.0) 调参未生效（log 显示 BoostTrack）。核实：OccluBoost 继承 BoostTrack，log 打父类 INFO，实例类型确为 OccluBoost；bb_venv 与 sam3_venv 同版 boxmot，同 detection+同帧范围 id 数一致（81 vs 80）。**碎片是 cba_test3 真实情况，非 bug，合并归 D。**
- 仅 cba_test3 单视频；prd 要 2–3 段，后续补。

### Deliverable

`docs/research/2026-07-10-shot-tracklet-contract.md` + `detect_shots.py` / `run_tracklets_per_shot.py` / `test_shot_tracklet_contract.py`。

**约束记录**：
- Constraint: tracklet_id 仅 shot 内唯一；全局引用用 (shot_id, tracklet_id)。
- Directive: tracker 只在 live shot 跑；非 live 段不产 tracklet；team/court 留 D 阶段。
- Confidence: 高（cut P/R=1.0 + 契约测试全过 + id 重置验证）。
- Scope-risk: 中（单视频；tracker 调参待 bb_venv 对齐）。
- Not-tested: 仅 cba_test3，未多视频；tracklet 碎片合并归 D（非调参 bug）。
- Next: C 收口 → D（离线全局关联 + Kali court projection + team）。

## 2026-07-11 — Phase D.1+D.2：tracklet summary + motion-only 关联 baseline（task 07-10-offline-global-association）

### 核心结论

motion-only 跨 shot 关联跑通：227 tracklet → 174 global id（合并 53），但 157（69%）uncertain/manual。
验证 prd 预期：motion 单特征信号太弱，须 +court/+team/+appearance 才能实质降 uncertain。

### D.1 tracklet summary

`tracklet_summary.py`：每个 tracklet 预计算 start/end/length、cx/cy 起止、vx/vy_px（像素速度）、mean_score、occlusion_count（内部 gap>3 计遮挡）。court/team/appearance 留 null（ablation 逐步加）。

统计：227 tracklet（shot1:80/shot3:74/shot5:73），length 1/18/442，短碎片 <5f 占 31%。

### D.2 motion-only 关联

`associate_global_motion.py`：hard constraints（同 shot 拒、时间顺序、速度上限 600px/s、gap 上限）→ motion cost（bbox 质心外推误差归一）→ union-find 贪心合并 → uncertain queue。

synthetic tests（同 shot 互斥/时间顺序/速度越界/gap/遮挡恢复/ambiguous）全过。

### 关键结果

- GAP_MAX=150：0 边（shot 间隔 417/198 帧全拒，跨比赛段太严）。
- GAP_MAX=500：2422 边，174 global id，但 69% uncertain。

### 含义

- motion-only 是 ablation 下限，框架正确但信号弱。
- 跨 shot 合并直播比赛段本质难：3 live shot 是不同回合，无 court/team 强行合并必错。uncertain queue 正确兜底。
- D.3 必须加 Kali court 投影 + team 才能降 uncertain（prd ablation 路径）。

### 产物

- `tracklet_summary.py` / `associate_global_motion.py` / `test_association.py`
- `/tmp/cba_c/tracklet_summary.jsonl`、`/tmp/cba_c/assoc/{tracks_global,qa_queue}.jsonl`

**约束记录**：
- Constraint: 同 shot 内不连（tracker 已关联）；跨 shot hard constraint 剪枝；uncertain 不强制合并。
- Directive: motion-only 仅 baseline；+court/+team/+appearance 按序 ablation。
- Confidence: 中高（框架 + synthetic tests 全过，motion baseline 符合预期弱信号）。
- Scope-risk: 中（单视频，GAP_MAX 待 tune）。
- Not-tested: 真实跨 shot 同一人 GT 未标；Kali/team 未接入。
- Next: D.3 +court（Kali H 投影 cba_test3）+ team（player_embed_team）ablation。

## 2026-07-11 — Phase D.3+D.4：court 投影 + QA patch replay（task 07-10-offline-global-association）

### 核心结论

D 转向 prd 本意：证据不足进 uncertain queue 人工 QA，不强求自动合并正确。
court 投影成功（3 shot H 全 OK，12170 tracklet 全回填 court_x/court_y），但加进自动关联 cost 反而 uncertain 升（132→144）——缺跨 shot 身份 GT，自动调参是黑盒。court 价值转给 QA 人工判断（同 court 位置=同人可能大）。

### D.3 court 投影

`court_project_tracklets.py`：每 live shot 抽 5 帧算 Kali H（journal 2026-07-09 证 H 稳），取 kp 最多的代表 H，投 bbox 底中到 court cm。
结果：shot1 kp49/shot3 kp45/shot5 kp47，court_x/y 范围合理（不同 shot 摄像机位不同，正是 court 区分球员依据）。

### D.4 QA patch replay

`apply_qa_patches.py`：append-only patches.jsonl（merge/split/set_global/reject）+ raw tracks_global → corrected_tracks_global。global_id 重连续编号，原始不覆盖。self-check 过。

### 关联 ablation 对比（GAP_MAX=500）

| 配置 | global_ids | accepted | uncertain | manual |
|------|-----------|----------|-----------|--------|
| motion only | 174 | 70 | 132 | 25 |
| motion+court | 214 | 58 | 144 | 25 |

court 叠加 cost 反升 uncertain。根因：无跨 shot 身份 GT，无法判对错；court cost 设计粗（标量速度丢方向、叠加而非替代 motion）。停止黑盒调参，转 QA 闭环。

### 产物

- `court_project_tracklets.py` / `apply_qa_patches.py`
- `/tmp/cba_c/{tracklets_court,court_H,tracklet_summary_court}.jsonl`
- `/tmp/cba_c/assoc/{tracks_global,qa_queue,patches,corrected_tracks_global}.jsonl`

### 未完成

- **QA 工具**：uncertain 157 个太多，人工全审不现实。需先抽典型 case 验证流程，再评估人工成本。
- 跨 shot 身份 GT：无，自动关联质量无法量化。promotion gate（IDsw -30%/IDF1 +3%）无法算。
- team 分队：未接入（ablation +team 跳过，因 court 已暴露黑盒问题）。

**约束记录**：
- Constraint: patch log append-only；原始 tracks_global 不覆盖；corrected 由 raw+patch replay 生成。
- Directive: 证据不足进 uncertain，不强制合并；court 用于 QA 人工判断而非自动 cost。
- Confidence: 中（court 投影 + patch replay 链路通 + self-check 过；自动关联质量无 GT 无法量化）。
- Scope-risk: 高（无跨 shot 身份 GT，D promotion gate 难闭环）。
- Not-tested: 真实 QA 人工操作成本未统计；team/appearance ablation 未做。
- Next: 抽典型 uncertain case 验证 QA 流程 + 估人工成本；或建少量跨 shot 身份 GT 才能评 gate。

## 2026-07-11 — Phase D.3 续：team 硬约束防过合并

### 核心结论

逐帧 team 分队（HSV+LAB+KMeans）作**跨队硬约束**，砍掉过合并：9 个合并组→4 个，gid36(23)/gid91(18) 过合并消失。剩余 4 组全同队、2-tracklet 小合并，合理。

### 做法（A 路线）

逐帧抽 team（team_cluster.py 复用，12170 行全标 A/B，ratio 0.55），聚合进 tracklet summary（逐帧投票多数 + team_confidence）。关联加硬约束：跨队禁止合并（USE_TEAM 默认开）。

### ablation 对比

| 配置 | edges | global_ids | uncertain | 合并组(>=2) | 最大组 |
|------|-------|-----------|-----------|------------|--------|
| motion only | 2422 | 174 | 132 | 9 | 23 |
| motion+team | 1185 | 192 | 133 | 4 | 2 |
| motion+team+court | 1185 | 223 | 144 | - | - |

team 砍跨队边一半，过合并清零。court 叠加仍反升 uncertain（设计粗，黑盒，停用）。

### 含义

- team 是净改进：防误合并，不增误合并。
- uncertain 69% 剩余 = 同队内多人难分，需 appearance（球衣/ReID）才能降。
- B 阶段已知 osnet 篮球增益有限，appearance 要重训或换号码 OCR。

### 远端执行

team_cluster CPU 重活但非模型推理（颜色聚类），用 sam3_venv 跑，不用 taskset 绑核降优先级（拖系统）。12170 行约 2 分钟跑完。

**约束记录**：
- Constraint: team 硬约束（跨队禁止合并）默认开；court 暂停（黑盒）。
- Directive: uncertain 剩余待 appearance（球衣/ReID/号码 OCR）。
- Confidence: 中高（team 硬约束净改进 + 过合并清零验证）。
- Scope-risk: 中（uncertain 仍高，自动质量未量化）。
- Next: 是否上 appearance（osnet 重训或号码 OCR），或 D 按 team 改进收口。

## 2026-07-11 — Phase D 收口：appearance ablation + V1 回退（task 07-10-offline-global-association）

### 核心结论

D V1 自动关联做完所有 ablation，team 硬约束是唯一净改进。court/appearance 叠 cost 反升 uncertain（黑盒）。osnet 同队不同人 cos med=0.682 区分不出，验证 B 结论。回退 per-shot IDs，uncertain 待号码 OCR/专用 ReID（超 V1）。

### appearance ablation

逐帧 OSNet 512d embedding（boxmot ReID GPU，12170 行），面积×score 加权均值聚合进 summary。关联加 appearance cost（余弦距离 W_APP=0.6）。

| 配置 | uncertain |
|------|-----------|
| motion+team | 133 |
| motion+team+appearance | 140（反升）|

appearance 叠 cost 抬 uncertain，和 court 同 pattern。根因：cost 叠加 + uncertain 阈值固定，任何新 cost 都抬高总 cost 超 uncertain。

osnet 区分力验证：同队跨 shot 不同人 cos med=0.682（同色球衣看着都像），硬 filter 也无阈值空间 → osnet 通用域对篮球无效。

### D 收口理由

1. 缺跨 shot 身份 GT，promotion gate 算不出（根本缺口）。
2. uncertain 69% 真难题，需号码 OCR/专用 ReID（超 V1 范围）。
3. court/appearance cost 黑盒，无 GT 调参无意义。
4. team 硬约束已是净改进（过合并清零），V1 可用。

按 prd「未过 gate 明确回退 per-shot IDs + QA」收口。

### 远端坑

198 重启 /tmp 清空（tracklets_court 本机有备份）。boxmot ReID 要 device=0 不接受 cuda；CUDA_VISIBLE_DEVICES=cuda 无效值要 unset。embedding 跑 ~1h（osnet 逐帧 + 视频解码）。

**约束记录**：
- Constraint: D V1 回退 per-shot IDs（C 产物）+ uncertain queue。
- Rejected: court/appearance 自动 cost（黑盒抬 uncertain，停）；osnet 通用域（篮球无效）。
- Directive: uncertain 待号码 OCR/专用篮球 ReID 重训，超 V1 新任务。
- Confidence: 中（ablation 完整 + osnet 验证一致 + team 改进实测，但自动质量无 GT 无法量化）。
- Scope-risk: 高（单视频 + 无跨 shot GT）。
- Not-tested: QA 人工成本未闭环；held-out gate 未算。
- Next: 标少量跨 shot 身份 GT / 号码 OCR 新任务，否则进 E。
