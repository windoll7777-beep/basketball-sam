# e018 会话整理：basketball-sam 当前方案

> 来源：会话 `e018a212-5f57-40a5-8f94-1fb7d3f9ccc1` 与当前仓库状态。用途：保留项目决策、运行命令、风险清单；真正约束写入 `.trellis/spec/`。

## 1. 项目定位

`basketball-sam` 是 CBA 篮球视频分析管线：

```text
检测 → 追踪 → 球场标定 → 球队聚类 → 战术板
```

当前最可用主路：

```text
RF-DETR / YOLO → tracker → tracks.jsonl → overlay mp4
```

## 2. 主机与职责

| 角色 | 主机 | 职责 |
|---|---|---|
| 本机 | Apple M1 8GB | 写代码、整理 spec、决策 |
| bb3 | MacBook-Pro-5.local / `10.126.126.3` | 旧写代码机；当前用于裸仓同步 |
| 198 | Ubuntu + CUDA GPU | 真正跑推理 / 训练 / 全量视频 |

约定：本机不跑 RF-DETR + tracker 重活；GPU 任务放 198。

## 3. Git / Trellis 状态

- 分支：`feat/rfdetr-bytetrack`
- Trellis 已接管项目纪律：`.trellis/spec/`、`.trellis/tasks/archive/`、`CLAUDE.md`
- `bb3` 裸仓：`~/git/basketball-sam.git`
- `.omc/` 已 ignore

Trellis 包划分：

| Package | Path | 定位 |
|---|---|---|
| `consumers` | `courtstate/consumers` | 稳定 CV / 视频脚本工具集 |
| `experiments` | `courtstate/experiments` | R&D 实验脚本，稳定后迁入 consumers |

## 4. 已落地脚本

### `courtstate/consumers/rfdetr_botsort_run.py`

职责：检测 + 追踪，输出 SAM3 兼容 `tracks.jsonl`。

关键决策：

- tracker 默认：`occluboost`
- 可选：`botsort` / `boosttrack` / `hybridsort`
- ReID 默认关闭；启用时传 ReID 实例，不传字符串名
- CUDA device 用整数 `0`，不要用字符串 `"cuda"`
- 球类别兼容：`ball` / `basketball` / `sports ball`
- 旁路：`VISION_NOTRACK=1`
- 断点：`VISION_RESUME=1`
- 帧数：`VISION_MAX_FRAMES=N`

### `courtstate/consumers/overlay_tracks.py`

职责：把 `tracks.jsonl` 画回原视频，输出 overlay mp4。

```bash
export OVERLAY_VIDEO=/tmp/refs/Basketball_Project/input_video/testing.mp4
export OVERLAY_TRACKS=/tmp/rfdetr_198_tracks.jsonl
export OVERLAY_OUT=/tmp/overlay.mp4
export OVERLAY_MAX_FRAMES=0
python courtstate/consumers/overlay_tracks.py
```

特点：纯 `cv2`；按 `frame_idx` 分组；每个 `obj_id` 固定颜色；label 用 `PLAYER{id}` / `REF{id}` / `BALL`。

## 5. tracks.jsonl 契约

共享 DTO：`courtstate/consumers/tracks_writer.py` 的 `TrackRecord`。

必备字段：

| 字段 | 含义 |
|---|---|
| `frame_idx` | 视频帧号，从 0 开始 |
| `obj_id` | 跨帧跟踪 ID |
| `cls` | `player` / `referee` / `ball` 等 |
| `x1,y1,x2,y2` | bbox 像素坐标 |
| `score` | 检测置信度 |
| `cx,cy,area` | 派生字段，写出时保留 |

写入优先走 `TrackRecord` + `write_track_record`。直接裸 `dict` 写 jsonl 只适合临时实验。

## 6. supervision 引入方案

定位：工具箱 / 胶水层，不替换主架构。

可用点：

| 能力 | 用途 |
|---|---|
| `sv.Detections` | RF-DETR / YOLO / SAM / tracker 中间格式 |
| `sv.ByteTrack` | A/B baseline，对照 occluboost / BoT-SORT |
| `sv.InferenceSlicer` | 小目标 / 球 recall，替代手写 SAHI |
| `sv.PolygonZone` / `sv.LineZone` | 半场、三分线、攻防转换等战术区域统计 |

推荐落地：

1. 198 上装 `supervision`，新增 `sv_bytetrack_run.py` 做 A/B smoke。
2. 若效果好，`overlay_tracks.py` 可选迁到 supervision annotators。
3. homography 稳定后接 `PolygonZone` / `LineZone` 做区域统计。

## 7. experiments 现状

| 方向 | 状态 | 下一步 |
|---|---|---|
| `sliding_window` | `patch_sw_v8.py` 当前最佳，旧 v2..v7 保留 | 评估是否继续 SAHI / slicer 路线 |
| `sam3_inference` | per-frame vs video-predictor 对比 | 显存受限时 per-frame；稳定输出迁 consumers |
| `team_clustering` | full/red sheet + render video | 主输出缺 `team_id`，未接入 runner |
| `court_calib` | CBA / kali / mask-inpaint 多路线 | homography 未稳定，先不迁 consumers |

## 8. 已知风险

1. 球 recall 低，小目标方案未收敛。
2. `tracks.jsonl` 现在没有 `team_id`，球队聚类未接主路。
3. 球场 keypoints / homography 未稳定，战术板只能半成品。
4. 60 帧 smoke 通过；698 帧全场未完成稳定性验证。
5. M1 8GB 本机不适合跑 RF-DETR + tracker 主流程。
6. `experiments/sliding_window/patch_sw_v2..v8` 是旧路线，要决定继续或封存。
7. 训练路线未定：第三方 HF 权重 vs CBA 数据自训。
8. `supervision` 只应先做 A/B，不应一次性重构主路。

## 9. 下次最小行动

推荐只做一个闭环：

```text
198 跑 698 帧 → 产出 tracks.jsonl → 本机 overlay → 人眼检查 ID 漂移 / 球 recall → 决定是否引入 supervision slicer
```

如果先写代码，优先级：

1. `rfdetr_botsort_run.py` 输出字段统一到 `TrackRecord`
2. 新增 `sv_bytetrack_run.py` 做 supervision A/B
3. `team_clustering` 输出 `team_id` 的最小契约设计
4. court homography 稳定后再动 `tactics_board.py`
