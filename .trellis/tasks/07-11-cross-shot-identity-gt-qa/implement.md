# E1 Implementation

1. 从 `qa_queue.jsonl` 和 accepted edges 分层抽样 pairs。
2. 生成左右/前后对比 contact sheet 或短视频，隐藏算法建议以减少偏差。
3. 人工标 `same/different/uncertain`；保存 evidence frames。
4. 双人复核关键样本并处理冲突。
5. 写 link-level evaluator，先跑 synthetic sanity。
6. 对 motion、team、court、appearance 产物统一评测。
7. 计时处理 20 个 uncertain cases，估算每场 QA 成本。
8. 写报告并决定 D 是否只保留 team hard constraint + per-shot fallback。

