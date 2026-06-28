# team 约束 id 限队内 减跨队互换

## 背景

break-loop 深挖 id 互换根因(见 archive 06-29-ab-bytetrack-botsort + journal):
- id 互换 593 次,互换时两框 IoU 中位 0.37、体型比 0.83(几何相近)
- **结构性问题**:几何关联(IoU)在球员重叠+体型相近时必然赌错 → 互换
- SAM 排除(慢/吃资源);现成篮球 ReID 权重不现成

## 目标

用 team 标签做**后处理 id 修正**:跨队互换的 id 拆开/重分配,使 id 只在队内连续。
预期砍掉**跨队互换**(几何相近但不同队)。队内 5 人互换仍存在(量小很多)。

## 架构决策:两遍式 post-hoc(不改 tracker)

时序矛盾:tracker 跑时无 team 标签(team_cluster 是后处理)。
故走**两遍式**:tracks → team_cluster 出每帧 team → **post-hoc id 修正** → tracks_fixed。
不改 boxmot 关联逻辑(融入 tracker 复杂度高,且 team 延迟可得)。

### id 修正规则(post-hoc)
1. 对每个 obj_id,统计其 team 历史的**众数**(该 id 多数帧属哪队)→ id 的"归属队"
2. 检测 id 的 team 与归属队**不一致的帧段**(互换嫌疑):该 id 此帧跑到错队
3. 嫌疑帧段:与归属队 id 分离,**不重新分配**(避免造新号),仅标记/隔离
   - 或更激进:嫌疑帧段内,按 team+位置最近邻,与同队孤立 id 重关联(需谨慎防新错)

## 验收标准

- [ ] 新增 post-hoc id 修正脚本,输入 tracks_team.jsonl → 输出 tracks_fixed.jsonl
- [ ] 量化:跨队互换次数(id 众数队与单帧 team 不一致的连续段)显著下降
- [ ] overlay 对比 fixed vs 原,视觉确认跨队不再互换
- [ ] 不引入新 id 爆炸(修正不应大量造新号)

## 执行环境

- 198 `~/bb_venv`,基线 `/tmp/ab_reid_exp2/tracks.jsonl` + `/tmp/team_full3/tracks_team.jsonl`
- NAS 传 overlay 对比

## 风险

- team 标签本身有误判(约 15% 颜色错)→ id 修正可能基于错的 team,引入新错
- post-hoc 修正无法找回 tracker 已丢失的检测(漏检救不回)
- 队内 5 人互换仍存在(本 task 不解决)
