# PRD: Kali H 真实轨迹稳定性验证（clip1 脚底投影）

## Goal

把真实 tracker 脚底坐标（clip1，bbox 底边中心）逐帧用 Kali H 投到战术板，画每个 id 的跨帧轨迹。**看轨迹平滑还是乱跳**——决定坐标投影路线可行性，不急着做产物 jsonl。

## Background

- journal 2026-07-08/09：Kali 原版 H 用户判断「比 far-only/weighted/hybrid 更稳」，前 10 帧战术板出图 OK，但用 **mock_tracks** 不是真实轨迹。
- journal 2026-06-29：YOLO-pose 场地标定阶段2失败（H 抖动 0.95-15，球员出框外推爆炸），CourtDetector 60%帧飞。
- 核心风险：单帧 H 看着稳 ≠ 真实轨迹稳。逐帧 H 抖动会让战术板上球员位置乱跳。
- 现有封装：`courtstate/experiments/court_calib/kali_tactics_demo.py` 的 `KaliCourtDetector.compute_homography(frame)`（world→img H，原版 RANSAC 35px）。

## 先决条件

- Kali 资产在 198 已被清（`/tmp/kali_pkg`、`/tmp/kali_repo_models/model_test.pth`、`/tmp/kali_env` 全没了）。
- sam3_venv 有 torch 2.5.1+cu121 + torchvision，能跑 Kali 模型（重取 pkg+model 即可，不需 kali_env）。
- 需重取：KaliCalib pkg（github.com/CEA-LIST/KaliCalib）+ model_test.pth(58MB)。

## Requirements

1. 输入：clip1 视频 + clip1_tracks_window.json（真实 tracker 框）。
2. 逐帧算 Kali H（复用 `KaliCourtDetector.compute_homography`）。
3. 每个框取脚底（bbox 底边中心）→ H 投到世界坐标 → 战术板画点。
4. 每个 id 跨帧连线成轨迹，不同 id 不同颜色。
5. 输出：战术板轨迹图（clip1 全程）+ H 稳定性量化指标：
   - H 成功率（多少帧算出有效 H）
   - 轨迹抖动指标：同一 id 相邻帧世界坐标位移的标准差（越小越稳）
   - 场内率（脚底投在场地内的框占比）
6. 路径走 env，不硬编码 `/Users/`。

## Acceptance Criteria

- [x] 重取 Kali pkg+model，在 198 sam3_venv 跑通逐帧 H。
- [x] 产出 clip1 战术板真实轨迹图（每个 id 一条跨帧轨迹线）。
- [x] 量化轨迹抖动 + H 成功率 + 场内率。
- [x] 明确结论：Kali H 真实轨迹是否够稳，能进入 tracks_court.jsonl 实现。

## 验证结论（实测 clip1，真实脚底投影，非 mock）

脚本：`kali_trace_stability.py`（复用 demo 的 KaliCourtDetector，逐帧 RANSAC H）。

### H 稳定性（核心结论）

| 指标 | 值 | 对比 |
|------|-----|------|
| H 成功率 | **100%** | CourtDetector 60%帧飞 |
| 关键点中位 | 44/91 | 够用 |
| 场内率 | 93% | — |
| 长命场内 id 抖动 median | **23cm** | 真实步幅水平 |

**结论：H 本身稳，可进入 tracks_court.jsonl。** 长命场内 id（65/308/314/66/95 等）轨迹可信（std <30cm）。
修正了 journal 旧认知「H 抖动 0.95-15 不稳」——那结论混入了出框外推的失败案例。

### 抖动长尾来源（非 H 问题）

- 短命 id（3-4帧，284/98/315）：出框外推飞（893-1333cm），预期行为。
- 偶发 max 跳变（100-400cm）：单帧 H 抖。
→ 进 tracks_court 前加 H 时序平滑 + 异常点剔除。

### 脚底取法对比（实测）

| 取法 | 抖动 median | mean |
|------|-----------|------|
| **框底边中心 (cx,y2)** | **23cm** | 82cm |
| 脚踝中点 (ankle_x,ankle_y) | 45cm | 99cm（脚踝偏高框高16%，且两脚独立抖动放大） |
| 融合 (ankle_x,y2) | 23cm | 83cm |

**默认采用框底边中心（数据上最稳）。** 脚踝 y 偏高不可用，脚踝 x 准但抖；位置校正留 tracks_court 阶段。

### 关键修正

- Kali 资产（pkg+model 58MB）已固化到 198 `~/kali_assets/`（之前在 /tmp 被清）。
- pose_feature_extract.py 加 keypoints dump（脚踝等 17 点坐标，供脚底/动作复用）。

## Out of Scope

- tracks_court.jsonl 产物实现（验证通过后另开 task）。
- H 时序平滑算法（若需，验证后再定方案）。
- 速度/位移正式特征抽取（验证先行）。

## Context

- 封装：`courtstate/experiments/court_calib/kali_tactics_demo.py`（`KaliCourtDetector`、`draw_fiba_full_court`、`world_to_canvas`）。
- 关联负结果：journal 2026-06-29 YOLO-pose 场地标定 H 不稳、CourtDetector 60%帧飞。
