# pose_team 公平对比 v2 判色

## Goal

pose_team_tuned.py：tracker 框固定，YOLO-pose 只做 torso crop，按 obj_id 多数投票固定 team，生成 clip1 review 与 v2 对比

## Requirements

- pose_team_tuned.py：tracker 框（tracks_window.json）固定，YOLO-pose 只负责裁 torso
- 每个 obj_id 收集多帧 torso 特征 → KMeans → 多数投票固定 team（去闪烁）
- 低置信 id 标 `?`，不强制分队
- 输出 clip1 review，与 team_cluster_v2 对比判色准确率

## Acceptance Criteria

- [ ] pose_team 与 v2 用同一批 tracker 框（公平对比，只比 crop 方法）
- [ ] obj_id 多数投票后闪烁明显减少
- [ ] test1 clip1 上 pose_team vs v2 判色准确率有量化对比
- [ ] 低置信 id 正确标 `?` 而非乱分

## Context

- 关联：父 task `07-06-session-crash-handoff-0706`
- pose 改造方向见 SESSION_HANDOFF.md 关键决策 1/2
- 当前 pose_judge.py 裸跑框会跳，需绑定 tracker 框

## Notes

- Keep `prd.md` focused on requirements, constraints, and acceptance criteria.
- Lightweight tasks can remain PRD-only.
- For complex tasks, add `design.md` for technical design and `implement.md` for execution planning before `task.py start`.
