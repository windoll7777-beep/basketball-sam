# Test11 strong-number candidate（2026-08-07）

## Why the legacy rule lost a valid anchor

旧规则把 frame gap 不超过 15 的连续读号压成一个 viewing bout。t27 在 213–237 帧有
12 个 subject-safe 完整读号，全部为 22，但仍只得到一票，无法满足两 bout 门。这把
“相关帧不能当 12 个独立样本”错误地扩大成了“连续视角永远只有一份证据”。

## New candidate

算法不读取 test11 track ID 或 owner verdict，只使用：

- subject-safe crop manifest；
- pose back-score / box height 质量；
- 完整两位读号；
- 时间跨度与 8-frame 固定分桶；
- Wilson repeated-read agreement lower bound；
- 稳定 team 和 team-specific roster；
- 任意第二个质量合格完整号码 hard conflict。

门槛冻结为：至少 3 个完整读号、agreement ≥0.8、Wilson lower bound ≥0.7、跨度 ≥16 帧、
至少 2 个时间桶、box height ≥120、back-score/height ≥0.1、无第二完整号码、号码属于
稳定 team roster。Wilson 值不是 named-number accuracy calibration。

## Result

输入为 34 tracklet / 2240 observation / 564 raw reads；subject-safety 保留 316 reads。

| Track | Strong evidence | Result |
|---|---|---|
| t27 | `22×12`, span 24, 3 buckets, Wilson LB 0.7575, stable A roster match | auto `A#22` |
| t2 | no quality-eligible full read, team A/B=99/71 | pending |
| t18 | `22×1`, span 0, Wilson LB 0.2065 | pending |
| t17 | `21×5 + 11×1`, Wilson LB 0.4365, 21 not in A roster | pending |

最终仅 t27 自动命名：1/34 tracklet（2.9412%）、70/2240 observation（3.125%）；其余
33 条保持 pending。三次独立输出逐字节一致，test10 未读取。

## Honest boundary

- 这是已知 test11 failure smoke，不是 unseen，也没有 game-disjoint named-number Gold；生产晋升关闭。
- t17 虽被机器自动阻断，但原因是号码冲突/一致性/team roster，不是 referee classifier 已识别。
- 下一步应做 team posterior + A/B/unknown/outlier 和 role evidence；它既能扩大安全号码覆盖，
  也能给 splitter 提供比 forced binary team 更独立的证据。
