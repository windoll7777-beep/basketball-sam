# 线B 短段GT + 人群密度选窗

## Goal

annot_helper 加人群密度评分惩罚 + 多短段(ANNOT_MULTI)，重生 3 个干净短段供标注

## Requirements

- annot_helper.py 新增人群密度评分（窗口内 track 数量惩罚），避免选到人挤人的窗
- 多短段输出：ANNOT_MULTI 环境变量控制，一次产出 3 个干净短段（非重叠）
- 短段筛选标准：人少、track 稳定、号码可辨（720p 约束）
- 复用现有 tracks_window.json 产物，不破坏既有流程

## Acceptance Criteria

- [ ] ANNOT_MULTI=1 跑 annot_helper 一次产出 3 个短段
- [ ] 每段人群密度评分 ≤ 阈值（人挤人窗被剔除）
- [ ] 短段可用于下游 web_annotate.html 标注
- [ ] 现有单短段流程（无 ANNOT_MULTI）行为不变

## Context

- 关联：父 task `07-06-session-crash-handoff-0706`
- 主脚本：`annot_helper.py`
- 720p 硬约束下短段需精挑，否则号码 OCR 无解

## Notes

- Keep `prd.md` focused on requirements, constraints, and acceptance criteria.
- Lightweight tasks can remain PRD-only.
- For complex tasks, add `design.md` for technical design and `implement.md` for execution planning before `task.py start`.
