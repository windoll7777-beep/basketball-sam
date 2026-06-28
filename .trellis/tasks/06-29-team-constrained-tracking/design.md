# Design: post-hoc 跨队 id 修正

## 算法

1. **id 归属队**:每个 obj_id 的 team 众数(多数帧属哪队)
2. **嫌疑段检测**:id 在某帧的 team ≠ 归属队 → 该帧该 id 是"跑错队"的互换点
3. **修正策略(保守版,首版)**:
   - 嫌疑帧的该 id row **降级标注**(team 标记为归属队,但 id 不变)
   - 不重新分配 id,不造新号(避免 id 爆炸)
   - 视觉效果:互换点处,跑错队的 id 被拉回正确队颜色(可能瞬间框位置还在错人身上,但颜色对)
4. **修正策略(激进版,可选 v2)**:
   - 嫌疑帧段内,把错队的 id row 与同队最近邻 id 做交换
   - 风险:可能造新错,首版不做

## 为什么保守版有效

跨队互换的本质:tracker 把 A 队的 id 串到 B 队球员身上。
保守版用 team 标签把这个 id "拉回 A 队颜色" → 视觉上不再跨队色乱。
代价:被串那几帧,框还在 B 队球员身上但显示 A 队色(短暂的"色框不符"),
但这比"两个 id 跨队横跳"视觉好得多。

## 输入输出

```
in:  tracks_team.jsonl (有 team 字段, 来自 team_cluster)
out: tracks_fixed.jsonl (team 修正后)
     + 对比报告: 跨队互换修正前后次数
```

## 模块

新增 `courtstate/consumers/fix_id_swap.py`:
- `id_dominant_team(rows) -> team`: 众数
- `fix(rows) -> rows`: 嫌疑帧 team 修正
- `report(before, after)`: 跨队互换次数对比
- env: `FIX_IN / FIX_OUT`
