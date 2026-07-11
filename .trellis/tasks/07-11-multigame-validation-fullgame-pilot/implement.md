# E2 Implementation

1. 恢复 198 后先完成 E0 smoke。
2. 建 validation manifest，人工确认覆盖面和 split。
3. 固定 detection/tracker 参数与 commit。
4. 批量生成 detections、shots、tracklets、team/court outputs。
5. 逐 clip 评测并做 error taxonomy。
6. 选择 held-out 比赛跑整场，验证 resume 和 artifact durability。
7. 计时 QA，汇总产品 SLO。
8. 未过 gate 时停止迁移，不用更多启发式掩盖。

