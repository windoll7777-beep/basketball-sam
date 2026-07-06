# pose 号码 OCR 实锤

## Goal

pose 找胸口位置 crop 号码区，跑 OCR，验证 720p 下 pose 能否救号码识别

## Requirements

- YOLOv8-pose 检测肩/髋关键点 → 定位胸口位置 → crop 号码区（替代按比例猜的 y[15%,50%]）
- 对同一帧样本分别用「比例 crop」「pose 心口 crop」喂 OCR
- 记录 OCR 置信度对比，720p 下 pose 能否救号码识别

## Acceptance Criteria

- [ ] pose 定位胸口比比例猜更准（视觉验证）
- [ ] pose crop OCR 置信度 vs 比例 crop 有量化对比
- [ ] 给出结论：720p 下 pose 救号码识别是否可行（预期无解，实锤一次）

## Context

- 关联：父 task `07-06-session-crash-handoff-0706`
- 号码识别低清路线 B/D 见 SESSION_HANDOFF.md
- 当前 OCR（uncertainty-jnr）为高清号码训，720p 效果差

## Notes

- Keep `prd.md` focused on requirements, constraints, and acceptance criteria.
- Lightweight tasks can remain PRD-only.
- For complex tasks, add `design.md` for technical design and `implement.md` for execution planning before `task.py start`.
