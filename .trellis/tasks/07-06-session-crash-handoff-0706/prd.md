# PRD: 会话崩溃交接 — keypoint_mapper_v3 战术板标注续接

## Goal

旧会话 `8030b9f6` 因 1655 条上下文触发 9router C1→codex/gpt-5.5 跨协议 400 崩溃。本 task 登记崩溃根因 + 当前工作状态 + 3 个未完成子任务，供新会话通过 `trellis mem` 或 breadcrumb 接续。

## Requirements

- 完整交接文档落盘：`SESSION_HANDOFF.md`（项目根目录）
- 当前卡点可复现：`courtstate/experiments/hota_eval/keypoint_mapper_v3.html` + 截图 `iShot_2026-07-06_13.54.38.png`
- 3 个未完成任务带上下文（线B短段GT / pose号码OCR / pose_team对比v2）
- 9router 崩溃防护规则写入 prd，新会话强制遵守

## 当前工作状态（崩溃时卡在哪）

**战术板关键点标注** — `courtstate/experiments/hota_eval/keypoint_mapper_v3.html`

流程：标 f1900 绿点编号 → 在战术板图 `tactical-board.com.png`（2047×1159）上点对应位置 → 导出坐标 → 转 FIBA 米坐标 → 算单应矩阵 H 投影。

v3 已修复 marker 层 pointer-events / transform 居中，用户能标上点。
**最后未完成动作**：用户截图 `iShot_2026-07-06_13.54.38.png`，要求"再识别一下是中场附近的点"，会话此时崩溃。

## Acceptance Criteria

- [ ] 新会话读 `SESSION_HANDOFF.md` 后能复述：项目架构、当前卡点、3 个未完成任务
- [ ] 识别 `iShot_2026-07-06_13.54.38.png` 中场附近的点，给出编号→坐标
- [ ] 完成 keypoint_mapper_v3 标注导出，拿到 H 矩阵投影坐标
- [ ] 推进 3 个未完成任务之一

## 未完成任务（旧会话 task list 提取）

| 旧ID | 任务 | 状态 |
|---|---|---|
| 14 | 线B 短段GT+人群密度选窗：annot_helper 加人群密度评分惩罚+多短段(ANNOT_MULTI)，重生 3 个干净短段 | in_progress |
| 20 | B: pose 号码 OCR 实锤：pose 找胸口位置 crop 号码区，跑 OCR，验证 720p 下 pose 能否救号码识别 | pending |
| 21 | 跑 pose_team on test1 clip1 对比 v2 判色：pose_team_tuned.py（tracker 框固定，YOLO-pose torso crop，obj_id 多数投票） | in_progress |

## 9router 崩溃防护规则（新会话强制）

- Constraint: 上下文控制 < 500 条消息，超了开新会话
- Constraint: 大上下文别用 C1/codex 路由
- Directive: 关键决策/状态写进 `.trellis/tasks/` 或 commit，别只放对话里

## 关联文件

- `SESSION_HANDOFF.md` — 完整交接文档（项目目标/架构/脚本清单/技术决策）
- 旧 transcript：`~/.claude/projects/-Users-zhangwendong-basketball-sam/8030b9f6-5f87-4b53-982c-61010c6c5aa7.jsonl`（22MB，grep 查历史细节）
