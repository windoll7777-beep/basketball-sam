# PRD: pose 特征区分度评估（ID 串号可行性）

## Goal

量化评估 pose 特征向量（9 角度 + torso_color + pose_quality）能否区分不同球员。**决定 ID 串号检测是否值得做**——避免重蹈 team-cluster(20%误判)/号码ReID(域差距) 覆辙，先实锤区分度再谈消费。

## Background

- journal 决定性结论：id 互换根因在 tracker 关联层，后处理颜色/号码标签救不了。
- pose 特征是新变量——理论上不同人体型/步态/姿态分布不同，可能区分同队相似球员。
- 但未验证：YOLOv8-pose 预训练（非 ReID 训练）的角度+颜色向量，区分度多大未知。
- 已有数据：`tracks_pose_s.jsonl`（clip1，953 行，16 id，98% pose 命中），`tracks_pose_s_c2.jsonl`（clip2，945 行）。在 198 `/tmp`。

## Requirements

1. 输入：`tracks_pose.jsonl`（可多 clip 合并）。
2. 每个 obj_id 聚合时序特征向量：
   - 9 角度的均值 + std（捕捉稳态姿态 + 动作幅度）
   - torso_color 6 维均值
   - 组成 ~24 维向量 / id
3. 量化区分度：
   - **同人帧间距离**：同一 id 不同帧的特征距离分布（baseline，应小）。
   - **跨人距离**：不同 id 聚合向量间距离（应大）。
   - 指标：同人距离 P50/P90 vs 跨人距离 P50/P90，比值越大区分度越好。
   - 可视化：t-SNE/PCA 降维看 id 聚类（可选）。
4. 关键判据：跨人距离是否显著 > 同人帧内距离。若重叠严重 → pose 区分不了，记录负结果。
5. 路径走 env/argparse，不硬编码 `/Users/`。
6. 纯分析脚本，不改 CV 主链路、不产出新 jsonl。

## Acceptance Criteria

- [x] 跑通 clip1+clip2 的 tracks_pose.jsonl，输出区分度报告（同人/跨人距离分布 + 比值）。
- [x] 给出明确结论：pose 特征能否区分不同人（区分度数值 + 是否值得做 ID 串号检测）。
- [x] 若有区分度，指出哪些特征维度贡献最大（角度 vs 颜色）。
- [x] 无 `/Users/` 硬编码；env 驱动。

## 评估结论（实测 clip1+clip2，34 id）

脚本：`pose_feature_discrim.py`（circular mean 角度 + z-score 颜色）。

| 指标 | 值 | 含义 |
|------|-----|------|
| 整体区分度 P50 | 3.49× | 跨人 vs 同人（被颜色主导） |
| **纯角度区分度 P50** | **1.46×** | 剥离颜色后，pose 几何区分度弱 |
| **队内（同色球衣）区分度 P50** | **2.18×** | 同队内分人——核心指标 |
| 颜色贡献 | 87.3% | 区分几乎全靠球衣颜色 |
| 角度贡献 | 8.9% | pose 几何贡献很小 |

**决定性发现**：队内 angle P50=0.325 ≈ 跨队 angle P50=0.319——pose 角度对「区分不同人」无独立贡献，区分度全来自 torso crop 颜色。

### 对 ID 串号检测的判断

1. **pose 角度救不了同队相似球员串号**——几何特征不是好的「身份特征」，与 journal 记录的 team_cluster 颜色聚类问题同类。
2. **颜色部分与 team_cluster 重叠**，但 torso crop（肩-髋四点）比整框抓色更精准，可能比 team_cluster 误判低（待对照实测）。
3. **角度的真正价值在动作状态非身份**——方差分析（id290 肘角 std 28°、id66 std 38°）显示它是好的「动作特征」，适合投篮/运球识别，不适合 ReID。

### 下一步建议

- ID 串号检测：若做，只能靠颜色（torso crop），价值有限（与 team_cluster 同质），**不建议单独立项**。
- pose 角度价值转向：动作识别（投篮/运球）而非身份区分。
- 球员追踪增强的真正杠杆仍是坐标投影（脚底位移/速度），非 pose。

## Out of Scope

- ID 串号检测算法实现（评估通过后另开 task）。
- tracker 主链路改造。
- pose 特征向量设计大改（用现有 9 角度+color，不引入新模型）。

## Context

- 上游：task `07-09-pose-joint-feature-extract`（已归档），产出 `tracks_pose.jsonl`。
- 数据位置：198 `/tmp/tracks_pose_s.jsonl`、`/tmp/tracks_pose_s_c2.jsonl`（sam3_venv 跑出）。
- 关联负结果：journal 2026-06-29 team_cluster 20%误判、2026-07-03 号码ReID 6路全负。
