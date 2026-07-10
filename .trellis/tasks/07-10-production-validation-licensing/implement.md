# Phase E Implementation

1. 选择 3+ 比赛、12–20 clips，写 manifest 和 split；人工确认覆盖面。
2. 对 test split 冻结参数和代码 commit。
3. 批量运行并生成逐 clip/逐比赛/combined 指标。
4. 抽样复核错误分类是否准确。
5. 运行一场完整比赛；记录失败恢复、运行成本和 QA 操作。
6. 用标准计时方法统计人工修正分钟/比赛小时。
7. 把稳定代码迁入 consumers，添加 tests、CLI/env 文档和 resume 行为。
8. 生成 SBOM/license BOM；许可证不明项不得标 green。
9. 写最终报告 `docs/research/2026-07-10-production-readiness.md`。
10. 给出 Go / Conditional Go / No-Go，不使用“基本可以”等模糊结论。

