# Phase B：体育专用 Tracker 低成本 A/B 结论

> 调研/评测日 2026-07-10。task `07-10-sports-tracker-ab`（父 `07-10-cba-production-tracking-roadmap`）。

## 结论：no-winner，OccluBoost 保留为主路

5 个候选（ocsort / bytetrack / deepocsort / strongsort / sfsort）在固定 detection cache + `v1_cleanmerge` GT 下，**没有一个稳定过 promotion gate**。OccluBoost 继续作 baseline/主路。

## 评测条件

- 检测缓存固定：`detections.jsonl`（RF-DETR，sha256 见下），3 clip × 100 帧。
- GT：`v1_cleanmerge`（player-only，已清非球员 + 人工确认干净 identity 归并）。
- 口径：player-only MOT（referee/ball 过滤掉，与 GT 同口径）。
- boxmot 19.0.0，sam3_venv（torch 2.5.1+cu121），198 GPU。

## Combined 指标（参考；跨 clip 拼单序列会放大 IDsw）

| tracker | HOTA | DetA | AssA | IDF1 | IDsw | Prec | Rec |
|---------|------|------|------|------|------|------|-----|
| **occluboost** | 49.55 | 82.38 | 29.85 | 43.14 | **51** | 91.18 | 93.97 |
| sfsort | 52.92 | 76.67 | 36.66 | 53.57 | 64 | 85.85 | 96.82 |
| deepocsort | 48.69 | 76.18 | 31.20 | 48.03 | 85 | 88.02 | 92.69 |
| strongsort | 48.06 | 74.87 | 30.99 | 46.16 | 56 | 85.68 | 94.81 |
| ocsort | 47.12 | 76.25 | 29.23 | 44.05 | 79 | 87.93 | 92.99 |
| bytetrack | 44.68 | 70.96 | 28.26 | 41.68 | 43 | 85.77 | 96.85 |

## Promotion Gate 判定（per-clip 为准）

Gate（任一，且 recall 降 ≤2pp）：AssA/IDF1 +3pp；或 IDsw −25% 且 HOTA 降 ≤1pp。

sfsort per-clip AssA vs occluboost：

| clip | sfsort AssA | occ AssA | 差 |
|------|-------------|----------|-----|
| clip1 | 68.67 | 76.53 | −7.86 |
| clip2 | 57.51 | 57.42 | +0.09 |
| clip3 | 48.54 | 61.09 | −12.55 |

sfsort per-clip AssA 无 +3pp；IDF1 三 clip 全降；IDsw combined 反升 25%。

**所有候选 per-clip 均未过 gate。sfsort combined 领先是跨 clip 拼接 artifact，不可信。**

## 人工复核（头对头 overlay）

occluboost vs sfsort 3 clip h2h overlay（左 occ / 右 sfs）人工观看：
- occluboost 遮挡后重现保号粘性更好。
- sfsort 断号密度略高。
- 结论与指标一致：occluboost 视觉更稳。

产物：`/tmp/cba_tracking_cycle/overlay/clip{1,2,3}_h2h.mp4`。

## 未跑候选

- **MixSort**：不在 boxmot 19.0.0，需自接；MIT 代码但权重/训练数据需独立核对。按 prd 可延后，未做。
- **Deep-EIoU**：仓库许可证不明，仅研究候选，未集成。

## 关键发现

1. **A 阶段 95.61 是同源虚高**：tracks 自评必然满分级。B 真 GT 口径下 occluboost combined HOTA 仅 49.55、AssA 29.85、IDsw 51。后续优化基线用这个，不用 95.61。
2. **combined 指标会放大 IDsw**：3 clip 拼单序列，tracker 每 clip 重置 id → combined 评测跨 clip 同 id 撞车。**promotion gate 看 per-clip**，combined 仅参考。
3. **ReID 候选（deepocsort/strongsort）需开 TRACK_REID=1**，默认 osnet 足球域，篮球增益有限。
4. **纯 bbox tracking 已到瓶颈**：5 候选都救不了身份。号码 OCR/场地约束/ReID 重训是 roadmap C/D 阶段方向，不在 B 范围。

## Deliverable

- experiments adapter：`courtstate/experiments/hota_eval/run_tracker_on_detections.py`、`eval_tracker_ab.py`。
- 检测缓存：`/tmp/cba_tracking_cycle/detections/{clip1,clip2,clip3}_detections.jsonl` + SHA256SUMS.txt。
- tracks 产物：`/tmp/cba_tracking_cycle/tracks/{clip}_{tracker}/tracks.jsonl`。
- metrics：`/tmp/cba_tracking_cycle/eval/ab_metrics.json`。

## 下一步

- B 收口，OccluBoost 保留。
- 进 C（shot/tracklet 契约）→ D（离线全局关联 + Kali court projection + team，这才加场地二维投影）。
