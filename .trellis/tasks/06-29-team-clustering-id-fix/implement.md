# Implement: Team Clustering 执行清单

## 有序步骤

1. [ ] 新增 `courtstate/consumers/team_cluster.py`
   - `extract_jersey_features(frame, bbox)`:取上躯干(15-60% h, 20-80% w),HSV+LAB 特征
   - `TeamClusterer`:calibrate(前N帧KMeans建心) + assign(nearest-centroid) + temporal_vote(滑窗投票)
   - `main()`:读 tracks.jsonl + 视频 → 写 team_assignment.json(按帧) + tracks_team.jsonl(cls+team)
   - env: `TEAM_IN/TEAM_VIDEO/TEAM_OUT/TEAM_CALIB_FRAMES/TEAM_VOTE_WINDOW`
2. [ ] 本机语法 + 单元自检(ast.parse + extract_jersey_features 抽帧验证)
3. [ ] sync 到 198,对基线 `/tmp/ab_reid_exp2/tracks.jsonl` 跑全量
4. [ ] overlay 按队着色 → 传 NAS 视觉验证
5. [ ] 量化:跨队串号(id 横跳两队的次数)对比基线,确认下降
6. [ ] trellis-check + 沉淀 spec + commit + finish-work

## 验证命令

```bash
# 语法
python3 -c "import ast; ast.parse(open('courtstate/consumers/team_cluster.py').read())"
# 198 全量
ssh bb198 'cd ~/basketball-sam && TEAM_IN=/tmp/ab_reid_exp2/tracks.jsonl \
  TEAM_VIDEO=input_video/cba_test1.mov TEAM_OUT=/tmp/team_out \
  ~/bb_venv/bin/python courtstate/consumers/team_cluster.py'
```

## 回滚点

team_cluster.py 是独立后处理,不碰 tracker 主路 → 任何一步失败不影响既有 tracks。
出问题直接停,tracks_team.jsonl 不产出即可。

## review gate

步骤4(overlay 视觉)是 review gate:两队区分不清就回到特征提取调 LAB 权重。
