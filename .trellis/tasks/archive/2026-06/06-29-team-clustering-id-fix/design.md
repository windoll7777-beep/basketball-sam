# Design: Team Clustering 按帧分队

## 核心决策:按帧分队 vs 按 id 全程分队

| 方案 | 做法 | 串号场景表现 |
|------|------|------------|
| **A. 按 id 全程** | 每个 obj_id 整体定队 | ❌ id 已串号(横跨两人)→ 全程定队必然错 |
| **B. 按帧/每检测框** | 每帧每个 bbox 独立判队 | ✅ 串号不影响,颜色是瞬时特征 |

**选 B**:team clustering 必须在每帧、每个检测框上独立判定,颜色特征是瞬时的,
不依赖 id 连续性。这正是它能修正串号的原因——即使 tracker 把两人标成同一 id,
颜色仍能把它们分到不同队。

## 数据流

```
tracks.jsonl (cls=player/referee/ball)
     ↓ [1] 从源视频抽帧,对每个 player bbox 取球衣区域
     ↓ [2] 提取 HSV/LAB 颜色特征(上躯干 15%-60% 高度)
     ↓ [3] KMeans 聚类(K=2 两队 + referee 已有 cls)
     ↓ [4] 时序投票(滑窗 N帧,防单帧误判闪烁)
     ↓
team_assignment.json (按帧标签) + tracks_team.jsonl (cls 细化)
     ↓
overlay_tracks.py(按队着色)
```

## 契约扩展

现有 `team_assignment.json = {teamA_oids, teamB_oids}` 是**按 id 全程**(方案A),不适合。
本 task 扩展为**按帧**:

```json
{
  "frames": {
    "0": [{"obj_id":1,"team":"A"}, {"obj_id":2,"team":"B"}, ...],
    "1": [...]
  }
}
```

并产出 `tracks_team.jsonl`(每行加 `team` 字段),overlay 读这个渲染。
保留旧 `{teamA_oids}` 格式作 fallback(render_team_video 兼容)。

## 球衣特征提取(参考 football_analytics_cv)

- 区域:bbox 的 y 方向 15%-60%(上躯干,球衣主体),x 方向 20%-80%(去边缘)
- 颜色空间:HSV(色相分离)+ LAB(感知均匀)双特征
- 特征向量:[hue_mean, sat_mean, white_score, dark_score, L_mean, a_mean, b_mean]
- referee:已有 cls 标签直接用,不参与聚类

## KMeans 聚类

- 仅对 cls=player 的框聚类,K=2(两队)
- 前 N 帧(如 30 帧)做 calibration 建立两队能心
- 后续帧用 nearest-centroid 在线判定 + 时序投票
- 球衣颜色相近的两队(如红vs橙)需 LAB 感知距离区分

## 风险与权衡

- **球队颜色相近**:HSV 区分不够 → LAB 感知距离兜底
- **球员背影/侧身**:球衣区域不全 → 多帧投票平滑
- **K=2 假设**:篮球是两队,若检测混入观众(同色) → conf0.5 已过滤,但需观察
- 不引入新依赖:sklearn KMeans / numpy 已在 bb_venv

## 模块边界

新增单文件 `courtstate/consumers/team_cluster.py`:
- `extract_jersey_features(frame, bbox) -> np.ndarray`
- `TeamClusterer` 类(calibrate + assign + temporal_vote)
- `main()` 读 tracks + 视频 → 写 team_assignment.json + tracks_team.jsonl

不改动 `rfdetr_botsort_run.py`(独立后处理层),overlay 改动可选(读 team 字段)。
