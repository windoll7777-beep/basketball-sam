# Multi-cue splitter development benchmark（2026-08-07）

## Scope and data discipline

- Development only：test3–9；test10 未读取。
- 完整输入：7896 observation、144 raw track、7270 个满足局部窗口条件的相邻边界。
- 895 张实际消费源帧由 materialization manifest 逐张 SHA256 校验；旧本地 JPEG 即使 bbox
  相同，只要 checksum 不同就拒绝。
- YOLOv8m pose 在隔离 GPU 环境抽取：7855/7896 有效，其中 7606 full、249 small fallback、
  41 missing。missing 不填补为正/负证据。
- 94 clean temporal pair 进入主分；7 questionable held 只诊断。号码 evidence 仅存在于已审
  pair 两端，故不允许用于 full-track 扫描定位。

## Evaluated cues

1. SportsMOT OSNet anchor/window cosine。
2. 固定 bbox 躯干 HSV histogram。
3. pose shoulder-hip HSV/Lab circular embedding。
4. frame gap、motion jump、velocity residual、bbox scale、occlusion score drop。
5. legacy forced A/B team change（只作弱诊断，不得单独切轨）。
6. subject-safe full two-digit number diagnostics（只在 pair side 可用）。

## Frozen results

| Candidate | LOO wrong cut | LOO true cut | Independence gate | Automatic |
|---|---:|---:|---|---|
| Generic appearance + secondary grid | 3 | 1 | mixed | off |
| Dual-colour localization consensus | 0 | 1 | fail: correlated colour | off |
| OSNet anchor + dual-colour consensus | 1 | 1 | pass | off |

独立结构门的唯一 LOO 假切位于 test9 同一 Gold component，边界为 raw `0:3` 的
frame 158→166；OSNet anchor、pose colour、fixed torso colour 与 forced team flip 同时偏高。
这说明当前数据下“外观 + 颜色变化”仍会把同一球员的视角/光照变化误判成换人。

全 development 事后 oracle 在
`appearance_anchor_min=0.25, pose_torso_window_min=0.4, jersey_window_min=0.5`
时得到 0 wrong / 2 true，但这个阈值看过 test9 后才成立，不能改写为 game-disjoint 成绩，
也不能开启自动切分。它只登记为下一场真正 unseen 数据到来前冻结的候选。

## Decision and next direction

- 不继续在相同 7 场上搜索更多阈值；这只会把 development oracle 过拟合得更漂亮。
- `automatic_split_enabled=false`，现阶段 splitter 只输出 advisory 候选。
- 下一步转向 test11 的 strong number anchor 与 team/role reject option：先解决已有人机事实约束的
  t27/t2/t18/t17，再把可靠号码/team-role 作为真正独立证据反馈给 splitter。
- 新增 game-disjoint 的真实换人边界和同人 hard negative 后，再复验冻结的 strict candidate。
