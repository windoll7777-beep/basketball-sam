# Design — Fixed-Detection Tracker A/B

## Detection Cache

在 experiments 层定义独立 `DetectionRecord`，不得复用需要 `obj_id` 的 `TrackRecord`：

```text
frame_idx:int, cls:str, x1:int, y1:int, x2:int, y2:int, score:float
```

缓存按 `frame_idx` 排序；同帧按 bbox 稳定排序。manifest 记录视频、模型、权重、conf、checksum、总帧数和总检测数。

## Adapter Boundary

每个 tracker adapter 接收完全相同的逐帧检测数组，返回 `TrackRecord`。候选原仓库输出先转换到统一 MOT/tracks.jsonl，再进入 TrackEval。

## Fairness Controls

- 相同检测缓存和 clip frame mapping。
- 相同 `player` 类过滤。
- 相同 track buffer 上限范围；候选特有参数单独记录。
- 禁止用 validation GT 选择每个 clip 的独立最优参数。
- 所有候选保存 raw 输出，不做 team/pose/人工后处理。

## Candidate Policy

- OccluBoost：当前 baseline。
- OC-SORT：BoxMOT 现成低成本候选；实验路径可用，商用仍受 BoxMOT AGPL 影响。
- MixSort：优先验证 MIT 代码；权重和数据权利单独核对。
- Deep-EIoU：验证体育 ReID 增量；仓库无明确 license，研究-only。

