# Role 难点样本物化方案（路 B 可行性研究，2026-08-07）

## 背景

role dry-run（§10）证明流程链路通，但 39 题全是球员——simultaneous 物化帧是场上球员密集
帧，抽不到裁判/场边/工作人员。要建真正可校准 role 拒识的 Gold，必须有非球员负样本，因此
需要"路 B"：重新解码视频，把含裁判/场边的帧物化进 role 包。本笔记只研究可行性，不动代码。

## 1. 原视频可访问性（可行）

- test3–9 原视频全部在本地 `~/Downloads/`（test3.mp4 … test9.mp4，test4 还有 .mov）。
- test11.mp4 也在 `~/Downloads/test11.mp4`。
- bb198 远端 artifact 根 `/home/d0ng/basketball-artifacts`（SESSION_HANDOFF §11.4），可做 GPU 物化。
- 全程不碰 test10。

## 2. 解码技术路径（成熟，不需新工具）

- `number_anchor_pipeline.py` 已有 `cv2.VideoCapture` 逐帧解码 + 按 bbox 裁 crop 的成熟逻辑
  （test11 `build-crops` 已用，产出 `outputs/test11-auto-audit/crops-v2/`）。
- `materialize_endpoint_video_frames.py` / `materialize_temporal_pair_samples.py` 提供逐帧 SHA
  绑定的 materialization manifest 模式（cross-track/simultaneous 已用）。
- 解码本身不是瓶颈：本地 CPU 可做（test11 这种短视频秒级），长视频可上 bb198 GPU。

## 3. 核心困难：裁判/场边帧怎么定位（这是真正的拦路虎）

**detector 不输出 referee class**：

- test11 tracklets `cls` 分布 = `{player: 2240}`——明明有裁判 t17，detector 把裁判也标成 player。
- 7 场 production-tracklets 同样 `cls` 全是 `player`，`role` 字段全 `None`。
- 项目用 YOLO（number_anchor_pipeline 里是 yolov8m-pose），类别表里没有 referee/staff。

**含义**：路 B 不是"解码视频"那么简单——解码前必须先知道**哪些帧/轨迹是裁判/场边**。但：

- Gold 没有裁判标签（只有 player component 纯度）。
- detector 不区分裁判。
- 这等价于要先解决"裁判检测"，而裁判检测正是 role 模块的产出目标 → **循环依赖**。

## 4. 三条可能的定位策略（各有代价）

### 4a. 人工预筛帧（最稳，但耗人力）

- owner 在原视频里人工定位裁判/场边出现的时段（拖播放器），列出 (game, frame_range)。
- builder 按这些范围解码 + 裁全图或全检测框，盲审 role。
- 代价：人工找帧时间计入最终验收；但 Gold 质量最高，无循环依赖。
- 适合：首版 role Gold，样本量不大（每场 5–15 个非球员样本即可校准拒识门）。

### 4b. 启发式候选 + 人工确认（折中）

- 用启发式挑"可能是非球员"的候选：孤立框（同帧 player 数少）、场边区域（court 外），
  小框、低检测分、pose 异常、颜色 outlier（复用 test11 team posterior 的 GMM outlier）。
- 这些候选**不作为标签**，只作为送审抽样池。
- owner 盲审这些候选的 crop，标 role。
- 代价：启发式可能漏掉真裁判（召回风险），但比 4a 省人工。
- 风险：启发式本身可能引入偏差（如只抽场边，漏掉场上裁判）。

### 4c. 引入裁判检测器（最重，不建议当前阶段）

- 训练或接入一个能输出 referee/staff class 的 detector。
- 代价：违背"不重训学习型路线"约束；CBA 裁判数据量不足以训练；与 SESSION_HANDOFF
  §1.3"不再回通用 embedding 路线"冲突。
- **当前阶段排除**。

## 5. 工作量与 GPU 评估

| 策略 | 人力 | 算力 | Gold 质量 | 循环依赖 |
|---|---|---|---|---|
| 4a 人工预筛帧 | 中（owner 找帧） | 低（CPU 解码即可） | 高 | 无 |
| 4b 启发式候选 | 低（owner 只盲审） | 中（GMM/pose 特征） | 中（召回风险） | 弱 |
| 4c 裁判检测器 | 低 | 高（训练/GPU） | 高 | 强（违反约束） |

## 6. 推荐与边界

**推荐 4a（人工预筛帧）作为首版 role 难点 Gold 路径**：

- 它是唯一没有循环依赖、Gold 质量最高、与现有解码工具（number_anchor_pipeline /
  materialize manifest）直接兼容的策略。
- owner 只需在每场视频里定位几个裁判/场边时段（不必逐帧），builder 负责解码+裁框+盲审包。
- 这与 SESSION_HANDOFF §12"人工只做最少、信息量最高的复核"一致：role 难点样本正是
  人工信息密度最高的地方。

**4a 的人工边界**：

- owner 不逐帧标注，只给 (game, frame_range, "这里疑似有裁判/场边")。
- builder 解码该范围，对范围内所有检测框生成盲审 crop（不告诉 owner 框的 cls/team/tracklet）。
- owner 盲审 crop 标 role，产出负样本 Gold。
- 这与 dry-run 已验证的 builder/validator/自检器链路完全复用，只需新增"按 frame_range
  解码全检测框"的物化步骤。

## 7. 与 named-number 的关系

- 路 B（4a）同样适用于 named-number：6/7 场缺 jersey votes，可用同样的"owner 指帧 →
  解码 → 裁号码 crop → 盲审 full_number"流程补齐。
- 即 owner 一次预筛帧，可同时喂养 role + named-number 两个 Gold——人工投入摊薄。

## 8. 未决问题（需 owner 拍板）

1. owner 是否愿意做"人工预筛帧"（每场拖视频找裁判/场边时段）？这是 4a 的前提。
2. 还是接受 4b（启发式候选）的召回风险？
3. 在 role Gold 建成前，是否先转 named-number（同样需要物化决策）？
4. 当前 dry-run 成果（代码 + 39 题正样本 + research）是否先 commit 固化？

## 9. 安全声明

- 全程未读 test10；未改 production；未改代码；未 commit。
- 研究仅用只读命令 + 已有冻结产物。

---

## 10. 4a 实现与 demo 验证（2026-08-07，已实现）

owner 选择策略 4a 后，已实现完整链路：

### 10.1 新增代码

- `role_hard_sample_materialize.py`：纯函数核心。`select_representative_picks` 按
  (tracklet, range) 取中位代表帧；`decode_frames` 用 cv2 解码指定帧到 jpg + SHA。
- `build_role_hard_sample_review.py`：组装盲审包。复用 role template / write_evidence_crop
  / checksum 绑定 / 防泄漏。crop 路径不含 game 名（避免泄漏）；source_frame_path 用相对
  包目录路径（保证跨目录 byte-for-byte 一致）。
- 测试：`test_role_hard_sample_materialize.py`(6) + `test_build_role_hard_sample_review.py`(3)。

### 10.2 demo 验证（test11，含已知裁判 t17）

config：`role_hard_sample_demo_config.json`，frame_range `[[77,83],[189,196]]`（t17 裁判段）。
产物 `outputs/role-hard-sample-demo-v1/`：

- review_cases=22（两个 range 内所有 tracklet 代表帧，**含 t17 裁判 2 个 pick**）。
- **关键证据**：t17 裁判 crop（frame78、frame193）成功裁进盲审包——这是路 A 做不到的。
- 防泄漏扫描全过（game/tracklet/frame/team/raw 均无泄漏）。
- byte-for-byte：两次构建全目录逐字节一致（含解码 source_frames）。
- 全量 `pytest -q courtstate` **533 passed /9 warnings**（524+9），0 回归。

### 10.3 仍待 owner

- demo 已证明"owner 给 frame_range → builder 解码 → 盲审包含裁判 crop"全链路通。
- 真正建 role Gold 需要 owner 在 test3–9（test3/4 缺 production-tracklets，暂用 test5–9）
  原视频里预筛裁判/场边 frame_range，builder 产出大规模盲审包，owner 盲审标 role。
- 这一步必须 owner 看视频给范围，无法自动化。

### 10.4 test3/4 覆盖缺口

- test3/test4 的 `production-tracklets.jsonl` 缺失（只有 test5–9 有）。
- 4a 首版只能在 test5–9 + test11 做；test3/4 需另补 tracklets 或用其他 detection 来源，
  不在本批次。
