# Design — Offline Global Association

## Tracklet Summary

每个 tracklet 预计算：

- start/end frame、shot、bbox 序列。
- 起止球场坐标与速度；无可靠 H 时为 null。
- team_id/team_confidence。
- 从无遮挡高清帧聚合的 appearance embedding 与质量分。
- 平均检测置信度、长度、遮挡/边界标记。

## Candidate Graph

节点为 tracklet，边为可能的前后关联。先用 hard constraints 剪枝，再计算：

```text
cost = w_time*time_gap
     + w_motion*court_motion_error
     + w_app*appearance_distance
     + w_team*team_penalty
     + w_quality*low_quality_penalty
```

权重只在 tune split 上调整，最多 3 轮。V1 可用 Hungarian/min-cost flow/受约束图匹配；选择最小可解释实现。

## Uncertainty

以下情况进入 QA：

- 最优与次优候选分差低于阈值。
- team/court/appearance 证据冲突。
- 跨切镜且无可靠外观或名单证据。
- 多个 tracklet 同时竞争一个 global ID。

## Patch Log

人工操作写 append-only JSONL：

```json
{"op":"merge","tracklets":[[1,4],[1,9]],"global_id":3,"operator":"...","timestamp":"...","reason":"manual_review"}
```

原始数据永不覆盖，corrected output 由 raw + patch replay 生成。

