# Design — Shot and Tracklet Boundary

## Flow

```text
video -> cut detector -> shots.jsonl
detections.jsonl + shots.jsonl -> per-shot tracker -> tracklets.jsonl
```

## Invariants

- `start_frame`/`end_frame` 均包含端点，shot 之间不重叠且覆盖全部视频帧。
- `shot_id` 从 0 连续递增。
- `tracklet_id` 只需在 shot 内唯一；稳定全局引用使用 `(shot_id, tracklet_id)`。
- 原始 `frame_idx` 始终是完整视频的 0-indexed 帧号。
- 切镜 detector 参数和版本写入 manifest。

## Failure Behavior

- 低置信切点保留 confidence，允许 QA 修改。
- 检测失败时输出单个 `unknown` shot，而不是中止整个 pipeline。
- 无检测 shot 可以存在，不能伪造球员记录。

