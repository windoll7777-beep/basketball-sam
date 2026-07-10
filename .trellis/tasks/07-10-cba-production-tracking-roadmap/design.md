# Technical Design — CBA 720P Production Tracking

## 1. Target Architecture

```text
720P broadcast video
  -> shot boundary detection
  -> RF-DETR detection cache
  -> per-shot MOT tracker
  -> raw tracklets
  -> optional team + Kali court-coordinate features
  -> offline global association
  -> uncertainty / QA queue
  -> corrected tracks + metrics + downstream export
```

核心原则：检测、在线关联、离线关联、身份确认和分析输出分层，任一层失败都能单独重跑。

## 2. Stable Data Contracts

### `detections.jsonl`

每条记录只描述检测，不包含 tracker ID：

```json
{"frame_idx": 0, "cls": "player", "x1": 10, "y1": 20, "x2": 50, "y2": 120, "score": 0.93}
```

### `shots.jsonl`

```json
{"shot_id": 0, "start_frame": 0, "end_frame": 318, "kind": "live", "confidence": 0.98}
```

`kind` 初期只需 `live/replay/unknown`；分类失败不得影响 boundary 本身。

### `tracklets.jsonl`

```json
{"shot_id": 0, "tracklet_id": 12, "frame_idx": 20, "obj_id": 12, "cls": "player", "x1": 10, "y1": 20, "x2": 50, "y2": 120, "score": 0.93, "team_id": null, "court_x": null, "court_y": null}
```

### `tracks_global.jsonl`

在 tracklet 记录基础上增加：

```json
{"global_id": 4, "association_confidence": 0.82, "association_status": "accepted", "association_reasons": ["same_team", "court_motion_ok"]}
```

`association_status` 仅允许 `accepted/rejected/uncertain/manual`。

## 3. Association Design

### Hard Constraints

- 同一帧不能把两个同时存在的 tracklet 合并成同一个 `global_id`。
- 已可靠定队且球队不同的 tracklet 不得合并。
- 超出合理时间间隔和球场速度上限的候选不得合并。
- 切镜边界默认重置在线 ID；跨切镜关联必须有额外证据。

### Soft Features

- 时间间隔与轨迹速度连续性。
- Kali 球场坐标和末端速度。
- 球队置信度。
- 由清晰帧聚合的 sports ReID embedding。
- 同时在场最多 5 名同队球员等阵容约束。

V1 优先最小代价匹配/图匹配，不新增大模型。每条关联保存 feature 分数和最终原因，支持回放和调试。

## 4. Evaluation Design

### Splits

- `screening`: 已有 3 个短片段，用于快速淘汰。
- `validation`: 至少 3 场比赛、12 个短片段，覆盖远景、篮下遮挡、快攻、阵地战、回放/切镜。
- `full_game_pilot`: 1 场完整比赛，只在候选通过 screening/validation 后执行。

测试集只能用于最终报告，不用于反复调参。

### Metrics

- Tracking: HOTA、DetA、AssA、IDF1、IDsw、MOTA、precision、recall。
- Product: IDsw/player-minute、uncertain 数量、人工拆分/合并次数、人工修正分钟/比赛小时。
- Runtime: FPS、GPU 峰值显存、墙钟时间、失败重试次数。

## 5. Error Taxonomy

所有错误至少归入：

- `missed_detection`
- `duplicate_detection`
- `short_fragment`
- `id_switch_occlusion`
- `id_switch_crossing`
- `camera_cut_leak`
- `wrong_team`
- `court_projection_outlier`
- `forced_bad_merge`
- `unknown`

代理不得只输出总指标而不做错误分类。

## 6. Commercial Boundary

- RF-DETR 代码当前为 Apache-2.0；仍需核对实际权重来源。
- BoxMOT 当前为 AGPL-3.0，实验可用，闭源商用需法律/授权决策。
- MixSort 代码为 MIT，但权重和训练数据需独立核对。
- Deep-EIoU 仓库未声明许可证，只能作为研究候选。
- SportsMOT 数据为 CC BY-NC，不能直接进入商用训练资产。
- TrackLab 为 MIT，可借鉴框架；SoccerNet GSR 为 GPL，不能整体复制进闭源核心。

## 7. Rollback Strategy

- 每个阶段单独输出文件，不覆盖上阶段产物。
- Tracker 候选失败时回退到当前 OccluBoost baseline。
- 离线关联失败时保留 per-shot 匿名 ID，加 QA 工具，不强行全局合并。
- 球场映射失败时 bbox tracking 仍可交付，`court_x/court_y` 置空并记录状态。

