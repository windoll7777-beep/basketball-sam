# 号码识别篮球域微调 减id互换

## Goal

TBD.

## Requirements

- TBD

## Acceptance Criteria

- [ ] TBD

## Notes

- Keep `prd.md` focused on requirements, constraints, and acceptance criteria.
- Lightweight tasks can remain PRD-only.
- For complex tasks, add `design.md` for technical design and `implement.md` for execution planning before `task.py start`.

---

## 决策: 放弃 (2026-06-29)

**微调不可行,卡在数据获取**:
- Roboflow basketball-jersey-numbers-ocr: key有效但权限不足下不了
- GitHub: 无现成篮球号码数据集
- 自标注: ROI够(2599大框帧),但需人工标~760张,几小时工作量 → 太费工

**前置验证(决定性)**: 号区放大crop后score仍0.01 → 不是分辨率问题,
是域差距主导。域差距理论上微调可解,但数据门槛卡死,放弃。

**id互换至此彻底收敛**: 所有低成本路(EWMA/team聚类/号码ReID免训练/号码微调)
全部验证,在当前资源(720p+无数据+boxmot)下无低成本解。接受现状。
