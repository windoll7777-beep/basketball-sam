# PRD: pose 关节活动特征抽取（torso crop + 关节角度）

## Goal

从视频 + tracks 跑 YOLOv8-pose，对每个 tracker 框匹配的人体抽 pose 几何特征（关节角度 + 躯干朝向 + 躯干-肢体夹角），输出独立 `tracks_pose.jsonl`，为后续 ID 串号检测（特征比对）和动作/战术分析打底。**不碰坐标投影**，本 task 只做关节活动特征。

## Background

- 用户目标（journal 2026-07-09）：脚底位移 + pose 关节活动作为追踪特征，缓解遮挡/交叉/同队球衣相似的 ID 串号。
- 已验证（journal 2026-07-04）：YOLOv8n-pose 预训练在 720p 下关键点「还挺准」，零训练可用。
- 已有资产：`pose_team_tuned.py`（torso crop HSV/LAB + obj_id 投票判队）、`pose_smoke.py`（单帧可视化）。

## Requirements

1. 输入：tracks 文件（`tracks.jsonl` 或 `tracks_window.json`）+ 视频路径。
2. 输出：`tracks_pose.jsonl`，每行一条记录，键含 `(frame_idx, obj_id)` 可与原 tracks JOIN，附加 pose 字段。
3. 特征向量（9 角度 + crop 向量 + 质量）：
   - **四肢关节角**：左/右肘（肩-肘-腕）、左/右膝（髋-膝-踝），共 4 个，单位度。
   - **躯干朝向角**：肩中点→髋中点向量角度（图像系，0°=正下方，顺时针），1 个。
   - **躯干-肢体夹角**：躯干中线 vs 上臂（肩→肘）/ 大腿（髋→膝），左右共 4 个。
   - **torso crop 向量**：肩-髋四点 crop 的 HSV+LAB 6 维（复用 `pose_team_tuned.feature`）。
   - **pose_quality**：有效关键点数 / 17（conf≥阈值且非 0,0）。
4. 遮挡处理：缺点的角度记 `null`，`pose_quality` 反映覆盖度；不全量丢弃。
5. pose 框↔tracker 框匹配：IoU≥阈值（默认 0.15），同 frame 内取 IoU 最大。
6. 不动主 `tracks.jsonl`、不改 `TrackRecord`、不改 tracker 主链路。
7. 路径走 env / argparse，不硬编码 `/Users/`。

## Acceptance Criteria

- [x] 跑通 `clip1_clip_clean.mp4` + `clip1_tracks_window.json`，产出 `tracks_pose.jsonl`，行数 ≈ tracks 总行数（无 pose 命中的框也输出，pose 字段为 null）。
- [x] 9 角度（膝中位156°/肘145°，运动态合理样本上数值合理（肘/膝 ~170-180°，朝向角稳定）。
- [x] `pose_quality` 在遮挡帧下降、清晰帧接近 1。
- [x] 至少一个 assert 自检覆盖角度计算（三点共线、单位度范围）。
- [x] 无 `/Users/` 硬编码；env 驱动。

## Out of Scope

- 坐标投影 / homography / 战术板轨迹（另 task）。
- tracker 主链路改造、ID 串号后处理（本 task 只产特征，不消费）。
- 动作分类（投篮/运球识别，远期）。

## Context

- 关联脚本：`courtstate/experiments/hota_eval/pose_team_tuned.py`（复用 torso crop、IoU 匹配、frame 索引逻辑）。
- spec：`.trellis/spec/consumers/tracks-io/index.md`（输出 jsonl 遵循字段约定，`ensure_ascii=False`）。
