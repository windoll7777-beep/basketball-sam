# Court 标定改进调研（2026-08-08）

## 背景

homography 精度问题（见 `2026-08-08-court-homography-accuracy-finding.md`）确认后，调研
改进 KaliCalib 标定质量的可行方案。

## 1. 根因诊断（v2 收紧标定扫 test9 多帧）

用 `court_calib/kali_infer_single_v2.py`（收紧 RANSAC 15px / 最小25内点 / 中位误差8px上限）
扫 test9 的 8 帧（0/30/60/90/120/150/200/250），**全部 REJECTED**：

| frame | keypoints | inliers | med_err(px) |
|---|---:|---:|---:|
| 0 | 43 | 17 | 5.66 |
| 30 | 40 | 18 | 5.90 |
| 60 | 41 | 16 | 6.05 |
| 90 | 38 | 14 | 7.71 |
| 120 | 43 | 21 | 6.44 |
| 150 | 36 | 14 | 6.89 |
| 200 | 35 | 16 | 4.80 |
| 250 | 30 | 14 | 3.42 |

**根因**：KaliCalib（DeepSportRadar/FIBA 预训练）对 test9 这个 CBA 场馆/机位的**关键点检测
系统性失败**——91 个球场关键点只检测到 30-43 个，RANSAC 内点 14-21 个（<25 阈值）。

含义：
- baseline pipeline（宽松）硬拟合出 H（内点14-21），是**垃圾 H**，自然不贴地板。
- v2 收紧门**正确拒绝**垃圾 H，但代价是 test9 完全无可用 court 坐标。
- 这是系统性问题（8/8 帧全拒），非个别帧差；调 sample/h-smooth/ref_frame 无效（hsmooth 与
  baseline 的 H 完全相同，已验证）。

## 2. court_calib 已有的改进尝试（项目内）

`courtstate/experiments/court_calib/` 已有多个改进脚本，说明前人深入研究过：
- `kali_infer_single_v2.py`：收紧筛选（本调研用，有效拒绝垃圾 H）
- `kali_hybrid_locate.py`：混合定位
- `kali_weighted_H.py`：加权 H
- `kali_iter_H.py`：迭代 H
- `kali_crossval.py`：交叉验证
- `cba_visual_audit.py` / `kali_trace_stability.py`：视觉审计/轨迹稳定

但这些都没解决"关键点检测系统性失败"的根本问题（它们是在 H 拟合层改进，关键点都没检测到
足够多，拟合层改进无效）。

## 3. 改进方案（按可行性/成本排序）

### 方案 A：手工标定关键帧（最可靠，每场费力）

- 人工在 test9 几个代表帧上标注球场关键点（底线角、中圈、罚球点等已知 FIBA 坐标的点）。
- 用 cv2.findHomography 算 H，作为该 shot 的标定。
- 可靠（人眼保证准确），但每场需人工标 3-5 帧，5 场 = 15-25 帧手工标注。
- 归 court_calib/07-14 任务，非本任务。

### 方案 B：微调 KaliCalib（被禁）

- 用 CBA 帧重训 KaliCalib 关键点检测器。
- **被 SESSION_HANDOFF §1.3 / §7 禁止**（学习型外观路线七连失败 + 数据少）。
- 不考虑。

### 方案 C：换标定方法（大工程）

- 非 KaliCalib：线条检测（Hough 检测球场线交点）、模板匹配等。
- CBA 球场线可能不如 FIBA 标准，需大量调参。
- 大工程，归 court_calib 任务。

### 方案 D：court 暂停，坐标作 advisory 保留（最小成本）

- 承认 KaliCalib 对当前 CBA 数据不可用，court 坐标作 advisory（趋势/粗位置），
  不作硬证据。
- role 拒识 / 全局身份图回到无 court 的多证据联合。
- 与 SESSION_HANDOFF §7D "坏 homography 关 court hard constraint" 一致。

## 4. 建议

- 方案 A（手工标定）是唯一可靠且不被禁的改进，但是重投入 + 归 court_calib/07-14 任务。
- 方案 D（暂停作 advisory）是诚实最小成本，让 role/identity 不依赖不可靠坐标。
- 本任务（08-06 automatic-identity-coverage）**不应陷入 court 标定改进**——那是 court_calib
  任务的范畴。建议本任务采方案 D，court 坐标 advisory 保留，推进 role/identity 的非 court 路线。

全程 `test10_opened=false`，未改 production 默认。

## 5. 重要纠正（2026-08-08，owner 提示"前面把 H 调得不错"）

owner 指出之前有把 H 调好的工作。git 历史证实：
- `e1b0824 feat(experiments):Kali H 真实轨迹稳定性验证脚本 + 结论`：用
  `kali_tactics_demo.py` 的 **KaliCourtDetector（weighted_H 加权 DLT）**，实测 clip1
  **H 成功率100%**、长命场内 id 抖动 median **23cm = 稳，可进 tracks_court.jsonl**。
- `4a404dd docs(journal):Kali H 真实轨迹稳定性验证结论（H 稳，可进 tracks_court）`。

**前面 §1-4 的"KaliCalib 系统性失败"结论是错的**——那是 court-space-pipeline 默认路径
（`kali_court.KaliCourtEstimator` + RANSAC findHomography）的结果；之前调好的是另一条路径
`KaliCourtDetector` + weighted_H。

### 5.1 两条路径对比

| 路径 | 类 | H 拟合 | test9 frame0 结果 |
|---|---|---|---|
| court-space-pipeline（我跑的） | kali_court.KaliCourtEstimator | cv2.findHomography RANSAC | v2 拒绝（内点14-21）；baseline 硬拟合垃圾 H 不贴地板 |
| kali_tactics_demo（之前调好的） | KaliCourtDetector | weighted_H（加权 DLT）+ far 点 | 成功，owner 判"更贴合" |

### 5.2 owner 目检 KaliCourtDetector 在 test9 frame0

- 比 pipeline 的 RANSAC **更贴合**地板线。
- **但三分线跑到外面/篮架那面**（应在场内）——单帧 weighted_H 用 far 点拟合，far 点分布
  集中一侧，另一侧（三分线/底角）外推失真。

### 5.3 修复方向（换路径，非重做）

1. court 坐标改用 **KaliCourtDetector + weighted_H** 路径（git 已验证 H 稳），不是 pipeline
   默认 RANSAC。这是配置/路径错误，不是技术天花板。
2. 三分线外推失真：可能需多帧聚合 H（e1b0824 的逐帧稳定性验证显示多帧抖动 23cm 稳），
   或补 near 点配准（当前只用 far 点）。具体待验证。
3. joiner 已写好（`join_court_coordinates.py`），换 H 来源即可复用，不需重写。

### 5.4 待决策

- 是否投入"让 court-space-pipeline 切到 KaliCourtDetector 路径 + 多帧聚合修三分线"——这是
  court_calib/07-14 任务范畴的实质改进，但对 role/identity 的 court 证据是正向。
- 或先采方案 D（advisory 保留），推进非 court 路线，court 改进留给 07-14。

### 5.5 逐帧 H 剧烈不稳（动态视频暴露，2026-08-08）

owner 看逐帧 KaliCourtDetector 渲染的对应视频，判"又不贴合了，明显不对"——与 frame0 单帧
FIBA 线图（贴合）矛盾。实测逐帧 H 差异（4 角点平均位移，相对 frame0）：

| frame | 位移 px |
|---|---:|
| 1 | 40 |
| **2** | **185840（H 崩）** |
| 5 | 310 |
| 10 | 1429 |
| 50 | 22382（崩） |
| 100 | 297 |

**根因**：KaliCourtDetector 逐帧 H 极不稳定——frame0 单帧碰巧较好（贴合），但 frame2/50 等
帧关键点检测差导致 H 完全崩溃（18 万 px 位移）。kali_trace_stability 报的 33cm 抖动只统计了
成功帧，掩盖了崩溃帧；动态视频暴露了帧间乱跳。

**含义**：
- 单帧 H（如 frame0）可用做静态标定，但**逐帧 H 必须时序平滑**才能用于动态轨迹。
- 修复方向：CP_H_SMOOTH（court_project 的跨帧中位+MAD 剔除崩溃帧 + 插值）。court-space-smoke
  的 hsmooth-v1 是干这个的，但之前实测它 H 与 baseline 一样（可能没真正生效/单 shot 无意义）。
- 这是 court_project_tracklets 配置/实质开发（需把 KaliCourtDetector 逐帧 H 接平滑逻辑），
  属 court_calib/07-14 范畴。

### 5.6 court 方向总结（2026-08-08）

- pipeline RANSAC 路径：test9 失败（v2 拒绝）。
- KaliCourtDetector 单帧 H：frame0 贴合（owner 确认），但三分线外推 + 逐帧崩溃。
- 逐帧 KaliCourtDetector：H 不稳（部分帧崩），动态不可用，需时序平滑。
- **结论**：court 坐标在 test9 没有现成可用的稳定产出。要可用需实质投入（H 时序平滑 +
  可能 near 点修三分线），属 court_calib/07-14 任务。本任务建议 court 作 advisory，推进非 court。

### 5.7 逐帧 H 灾难性不稳的量化（2026-08-08 最终结论）

经多轮可视化迭代（owner 目检逐帧画线视频"疯狂抖动"），量化 test9 逐帧 H 抖动：

- 150 帧 H 全部 valid（detect 不拒绝），但**相对 consensus 位移**：
  median=286px, mean=3247px, p90=3915px, **max=279597px（H 完全飞）**。
- **97% 的帧位移>50px**，83% 的帧>100px —— 几乎全部帧都偏。
- 相邻帧跳变 median=220px（每帧跳 220px）—— 这就是 owner 看到的"疯狂抖动"。
- 11 帧滑动中值滤波无效：因为坏帧占 97%，中值本身被坏帧主导。

**根因最终确认**：KaliCalib 对 test9 这个机位**逐帧关键点检测系统性差**（v2 收紧门 8/8 帧全
拒绝已证明），只有极少数帧（如 frame0）能算出好 H。这不是调参/时序平滑能解决的——好帧太少，
任何逐帧方法都被坏帧淹没。

**只有手工标定**（人标注 test9 关键帧的球场关键点 → findHomography）能产出稳定可用 H，属
court_calib/07-14 任务的重投入，非本任务。

### 5.8 court 在本任务的最终处置

- court 坐标在 test9（及推测 test5-8 同机位问题）**不可用作硬证据，advisory 都勉强**。
- role 拒识信号分析已证明：无 court 时 role 信号不足（§3）；但 court 不可用，只能走非 court
  多证据联合（颜色/纹理/同帧约束等）。
- **本任务（08-06）停止 court 深挖**，court 改进归 court_calib/07-14。court 坐标相关代码
  （joiner/test9 产物）保留作 advisory 参考，不进 production。
- 全程 `test10_opened=false`，未改 production 默认。
