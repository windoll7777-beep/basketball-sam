# Team Clustering 球队聚类根治 id 串号

## 背景

A/B 对比排查结论(见 archive/2026-06/06-29-ab-bytetrack-botsort + journal):
- 框抖动已解决(EWMA `smooth_tracks.py`)
- **id 串号卡在参数天花板 339 次/913帧**,根因 = RF-DETR 只给泛化 `player` 类,
  球员交错时纯 IoU+osnet ReID 无法区分相似球员
- 解法:给 player 打队伍标签,id 关联限定队内 → 跨队天然不串

## 目标

实现 team clustering(球衣颜色 HSV/LAB + KMeans),**按帧/tracklet 分队**
(不按 id 全程——id 已串号则全程分队不准),产出 `team_assignment.json`。

## 关键约束

1. **按帧分队,不按 id 全程**:串号场景下同一 id 可能跨队,必须每帧/每检测框独立判定队伍
2. **取球衣区域**:上躯干(15%-60% 高度)避开号码/裤子干扰(参考 football_analytics_cv)
3. **时序投票防闪烁**:单帧颜色误判时,用历史 N 帧投票稳定
4. **复用既有契约**:`team_assignment.json` 格式 `{"teamA_oids":[], "teamB_oids":[], "referee_oids":[]}`,
   `render_team_video.py` 已能消费。但本 task 需扩展为按帧标签(见 design)
5. **不改 tracker 主路**:team clustering 作为独立后处理层(track → team_assign → overlay)

## 验收标准

- [x] 新增 team clustering 脚本,输入 tracks.jsonl + 源视频,输出每框的 team 标签
- [x] 产出 team_assignment.json + 带队标的 tracks_team.jsonl(加 team 字段)
- [x] overlay 按队着色(扩展 overlay_tracks.py 支持 team 字段),两队区分清晰(ratio 0.57)
- [x] calibration 仅用孤立框(IoU≤0.1)避免多人框(44% 重叠)污染能心
- [x] 时序投票(VOTE_WINDOW)压平遮挡瞬间颜色误判

## 范围边界(本次不做)

**id 互换(id switch)是 tracker 关联层问题(593 次),team clustering 无法根治**
——颜色标签跟着 id 走,id 在两人间横跳时,标签随之跳到错的人。
team clustering 解决的是"颜色分类",不是"id 关联"。id 互换单立方向处理
(换 tracker / 号码 ReID / SAM3 遮挡恢复)。

## 成果价值

球衣分类本身是独立可复用能力:可视化、战术板、后续号码识别的队内限定基础。

## 执行环境

- 198 `~/bb_venv` (torch 2.6.0+cu124),`~/basketball-sam` 镜像
- 测试视频: `input_video/cba_test1.mov`,基线 tracks: `/tmp/ab_reid_exp2/tracks.jsonl`

## 参考实现

- [football_analytics_cv/team_classifier.py](https://github.com/Smithaker10/football_analytics_cv) — HSV/LAB + KMeans + 时序投票
- 详见 `.trellis/spec/experiments/team-clustering/index.md` 战略定位
