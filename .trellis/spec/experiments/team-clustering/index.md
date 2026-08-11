# team_clustering 子目录规范

> 3 个独立工具，处理同一 tracks.jsonl 但输出不同视图。

---

## 战略定位：减串号的核心手段（2025 SOTA 调研结论）

> ⚠️ **2026-06-30 更新（成熟方案调研，task mature-tracking-solutions-research）**：
> "team clustering 是减串号根本手段"已**被实测推翻**——见下方"已知边界"。
> 全量调研结论：所有篮球/体育 repo 的 tracking 层都用通用 tracker（ByteTrack/DeepSORT/BoT-SORT），
> id switch 是关联算法结构性盲区，换 repo 绕不开；三条减串号路（team/号码/场地）已**全部验证为负**。
> 真正增量在 **tracker 主路替代（OC-SORT boxmot 已收录/Hybrid-SORT 自接）+ 定量评测（HOTA/IDF1/IDsw）**。
> 详见 `journal-1.md` 2026-06-30 段 + `.trellis/tasks/06-30-mature-tracking-solutions-research/research/candidates.md`。
> team clustering 的正确定位是**独立球衣分类能力**（可视化/战术板/号码识别队内限定基础），**非 id 互换解法**。

球队聚类不只是可视化——它是 **解决 tracker id 串号的根本手段**。
A/B 对比排查结论（见 journal 2026-06-29）：RF-DETR 只给泛化 `player` 类，
球员交错时纯 IoU+osnet ReID 无法区分相似球员，**串号卡在 339 次/913帧（参数天花板）**。
给 player 打上队伍标签后，id 关联限定在队内（5v5），跨队天然不串 → 直接砍掉跨队串号。

**已有雏形**：`player_red` / `player_blue` cls 区分（见 `make_red_sheet.py`）。

### 突破方向（按 ROI，2024-2025 参考）
1. **Team Clustering（本目录，最务实）** — KMeans 球衣 HSV/LAB 颜色聚类。
   参考 [football_analytics_cv/team_classifier.py](https://github.com/Smithaker10/football_analytics_cv)：
   取球员上躯干（15%-60% 高度）球衣区域做特征，避开号码/裤子；时序投票防闪烁。
2. **Jersey Number OCR** — 号码是唯一 ID，比颜色可靠。
   [CVPRW2025 uncertainty-jnr](https://github.com/lukaszgrad/uncertainty-jnr) 85.62% tracklet 准确率；
   [篮球号码 OCR 数据集](https://universe.roboflow.com/roboflow-jvuq/basketball-jersey-numbers-ocr)。
3. **专用球员 ReID**（替 osnet）— [jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline) 的 Centroid-ReID。
4. **SAM3 mask 恢复**（项目已有 `sam3_*` 脚本）— 遮挡时 mask propagation 辅助，仍需配合本目录聚类。

**落地顺序**：方向1（复用本目录雏形）→ 评估队内 5v5 串号 → 方向2 号码 OCR → 方向4 SAM3 恢复。

---

## 实现现状（task 06-29-team-clustering-id-fix）

**已实现** `courtstate/consumers/team_cluster.py`：按帧球衣颜色分类（HSV+LAB + KMeans + 时序投票）。
- 关键：**calibration 仅用孤立框**（IoU≤0.1），因 44% player 框互相重叠（紧贴/多人框），
  抓色会混入邻居球衣污染能心。孤立框 calibration 后 ratio 0.73→0.57（接近理想 0.5）。
- 球衣区域：bbox 上躯干 25-55% 高度 / 30-70% 宽度（内收避开邻居与背景）。
- 输出 `team_assignment.json`（按帧）+ `tracks_team.jsonl`（加 team 字段）。
- overlay 扩展支持 team 字段着色（A=红 B=蓝 referee=黄）。

**已知边界**：team clustering **不解决 id 互换**（593 次，tracker 关联层问题）。
颜色标签跟随 id，id 横跳时标签随之错位。id 互换单立方向（号码 ReID / SAM3 遮挡恢复）。

**可复用价值**：球衣分类是独立能力——可视化、战术板、号码识别队内限定的基础。

### 号码锚定接入合同（2026-08-06）

- team 只做号码候选限定与冲突否决，不能证明两条轨是同一人。
- tracklet 级多数票必须达到 `top_fraction >= 0.80` 且至少 3 个观测；否则写
  `team_unknown`，不得把所有缺 team 轨塞进同一个 U 组。
- 同一 tracklet A/B 频繁翻转是质量告警，不允许用简单多数强行选队。
- team 文件与人工 override 分层：自动 team 可被人工修正；人工修正必须落 checksum
  绑定的 review fixture，不能隐藏在脚本常量中。

### Posterior + reject option 合同（2026-08-07）

- 禁止把 per-observation 聚类结果用 per-id 多数票全程覆盖；每帧必须保留 component
  posterior、原 component、A/B/unknown/outlier status，track summary 只能另表派生。
- mixture 只在 isolated player box 上校准，低似然写 `outlier`，低 component posterior 写
  `unknown`。它们都不是 A/B 的反证，也不得被迫分到距离更近的一队。
- component 语义必须由 strong-number + team roster 或等价真实锚定向；无锚时只能输出
  `cluster_only` 且 team=unknown。只有单队锚时若按两队比赛假设推断另一 component，报告
  必须显式写 `single_anchor_complement_inference=true`。
- GMM component posterior 不是经过 true-team Gold 校准的正确率。没有 game-disjoint team/role
  Gold 时固定 `team_probability_calibrated=false`、`production_promotion_allowed=false`。
- track 同时含足量 A/B 观察应写 `suspected_team_transition`，高 outlier 比例只能写
  `non_player_or_colour_model_outlier`，不得直接等价为 referee。逐帧序列仍是 splitter/role
  后续证据，不能被 summary 抹平。

---

## 文件清单

| 文件 | 输入 | 输出 | 用途 |
|------|------|------|------|
| `make_full_sheet.py` | tracks.jsonl | full team cluster sheet | 全队聚类预览 |
| `make_red_sheet.py` | tracks.jsonl | red team sheet | 红队单独 |
| `render_team_video.py` | tracks.jsonl | mp4 | 队伍聚类可视化 |

---

## 共同约定

### 输入 tracks.jsonl
复用 `consumers/tracks-io/index.md` 中的 `TrackRecord` 规范。读取时按 `obj_id` 分组。

### 输出路径
当前多数硬编码 `/tmp/`（参考 `make_full_sheet.py:4` 的 `OUT = "/tmp/kali_full/CONTACT_FULL.jpg"`）。

**反模式（待规范化）**：
- 硬编码 `/tmp/` 或 `/Users/d0ng/...`
- 输出路径无后缀区分（full / red 混用同名）

### PIL vs OpenCV
仓库两个工具用 PIL（`make_full_sheet.py:2` `from PIL import Image`），一个用 OpenCV（`render_team_video.py`）。**保持各自工具的原有栈**——不强求统一。

---

## 三工具差异

### make_full_sheet.py vs make_red_sheet.py

两份 sheet 的关键差异：
- `make_full_sheet.py`：所有队伍，每行 5 cols
- `make_red_sheet.py`：仅红队（筛选 `cls == "player_red"`）

共享的 grid 生成逻辑应**考虑提取**，但目前**不强制**（避免一次性改动）。

### render_team_video.py

- 与 `consumers/sam3_overlay.py` 功能重叠（都是 tracks → 视频）
- 区别：本工具叠加"队伍聚类色块"，不是单 bbox
- 待规范化：迁出到 consumers 或保持独立

---

## Pre-Development Checklist

修改前必读：

1. `consumers/tracks-io/index.md` — TrackRecord 复用
2. `consumers/scripts/index.md` — env / argparse / main 模式
3. `experiments/index.md` — R&D 阶段总则

---

## Quality Check

- [ ] 输入文件用 argparse 或 env（不硬编码路径）
- [ ] 输出目录 `mkdir(parents=True, exist_ok=True)`
- [ ] 大文件 grid 生成时不一次性加载全图（用 thumbnail）
- [ ] print 状态行带 `flush=True`
- [ ] 不修改 TrackRecord 字段（读时转 dict，写时如需新格式另起 spec）
