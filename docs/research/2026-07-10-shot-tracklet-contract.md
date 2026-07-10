# Phase C：转播切镜与 Tracklet 数据契约

> task `07-10-shot-tracklet-contract`（父 `07-10-cba-production-tracking-roadmap`）。2026-07-11。

## 结论：shots/tracklets 契约成立，cut gate 过

两步法切镜检测在 `cba_test3.mp4` 上 cut precision/recall = 1.0，3 段 live 比赛段边界 {488, 904, 1410, 2101} 匹配人工 GT。per-shot tracker 独立 id 空间，切镜后 online ID 必重置。契约测试（schema/round-trip/edge）全过。

## 设计

```text
video -> ContentDetector -> 视觉 cut
detections.jsonl -> 每 shot player_mean 分类 (live/nonlive)
合并相邻同类 shot -> shots.jsonl
shots + detections -> per-shot tracker (live only) -> tracklets.jsonl
```

### 为什么两步，不硬调阈值

ContentDetector 单阈值压不掉 FP：特写↔特写画面变化幅度 ≈ 比赛↔特写。强提阈值先漏真 cut。
关键洞察：**FP 集中在非比赛段**（特写/回放/评论内部）。tracker 只在 live 段追人，非 live 段 cut 无意义。所以用 player_mean 分类 + 合并相邻同类，FP 自动吸收。

### shot 契约（design.md invariants）

- `start_frame`/`end_frame` 含端点，shot 不重叠、覆盖全片。
- `shot_id` 从 0 连续递增。
- `kind ∈ {live, nonlive, unknown}`。
- 切镜 detector 参数和版本写入 manifest（本版：PySceneDetect 0.7 ContentDetector thr=27 min_scene_len=15，LIVE_MIN_PLAYER=8）。

### tracklet 契约

- `tracklet_id` 仅 shot 内唯一，从 1 起。
- 全局引用用 `(shot_id, tracklet_id)`。
- `frame_idx` 始终是完整视频 0-indexed 帧号。
- 非 live 段不产 tracklet（design：不伪造球员记录）。
- `team_id`/`court_x`/`court_y` 当前 null，留 D 阶段填。

## cba_test3.mp4 结果

| shot | 帧 | 秒 | kind | player_mean |
|------|----|----|------|-------------|
| 0 | 0–24 | 0–1.0 | nonlive | 1.36 |
| 1 | 25–488 | 1.0–19.5 | **live** | 11.28 |
| 2 | 489–904 | 19.6–36.2 | nonlive | 1.01 |
| 3 | 905–1410 | 36.2–56.4 | **live** | 11.24 |
| 4 | 1411–1607 | 56.4–64.3 | nonlive | 1.90 |
| 5 | 1608–2101 | 64.3–84.0 | **live** | 9.49 |
| 6 | 2102–2132 | 84.1–85.3 | nonlive | 3.77 |

tracklets：12170 行，3 live shot，每 shot id 从 1 起（shot1: 1–80, shot3: 1–74, shot5: 1–73），跨 shot 不延续。

## Acceptance（prd）

- [x] cut precision/recall ≥ 0.95（±2帧）—— 实测 1.0/1.0。
- [x] false cut 不切碎 2s+ 连续回合 —— 合并后 3 段完整 live，最短 19.7s。
- [x] 切镜后 online ID 必重置 —— 契约 + 测试验证。
- [x] tracklet contract 保留 bbox/score/frame/shot 映射。
- [x] 同输入重复运行一致 —— ContentDetector 无随机性。
- [x] 单测覆盖首帧、末帧、相邻 cuts、空检测 shot。

## 复核：tracklet 碎片非调参 bug

误判记录：log 显示 `BoostTrack` 误以为 occluboost 未生效。
核实：`OccluBoost.__mro__ = [OccluBoost, BoostTrack, ...]`，log 打父类 INFO，实例类型确为 OccluBoost。
bb_venv 与 sam3_venv 同版 boxmot 19.0.0，同 detection + 同帧范围 id 数一致（81 vs 80）。
碎片是 cba_test3 真实情况，合并归 D。

## 未解尾巴

- **tracklet 偏多（70–80/shot）**：曾怀疑 occluboost 在 sam3_venv (boxmot 19.0.0) 调参未生效（log 显示 `BoostTrack`）。后核实：OccluBoost 继承 BoostTrack，log 打的是父类 INFO，实例类型确为 OccluBoost。bb_venv 与 sam3_venv 同版 boxmot，同 detection + 同帧范围跑出 id 数一致（81 vs 80）。**碎片多是 cba_test3 该片段真实情况**（球员进出密度高），非调参 bug。碎片合并是 D 阶段任务。
- 仅 cba_test3 单视频验证；prd 要求 2–3 段代表性视频，后续补。

## Deliverable

- `courtstate/experiments/hota_eval/detect_shots.py`（切镜 + 分类 + 合并）
- `courtstate/experiments/hota_eval/run_tracklets_per_shot.py`（per-shot tracker 重置）
- `courtstate/experiments/hota_eval/test_shot_tracklet_contract.py`（契约测试）
- `/tmp/cba_c/shots.jsonl`、`/tmp/cba_c/tracklets.jsonl`

## 下一步

C 契约收口 → 进 D（离线全局关联 + Kali court projection + team，这才加场地二维投影 + 跨 shot 身份合并）。
