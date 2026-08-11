# v46 → court join 合同审计（2026-08-11）

## 已确认事实

1. `run_anchor_flow_court.py` 输出逐帧 `frame_idx/H/h_source/inliers/
   reprojection_err_px`，但没有 `shot_id`。
2. v46 已在调用时接收 shots 并把 nonlive 帧标成 unavailable，因此投影层不应再次猜 shot。
3. `court_project_tracklets.py` 已有唯一应复用的 bbox 脚点投影函数
   `project_foot_to_court_status`。
4. 旧 `select_h` 允许 nearest sampled H 或 representative fallback；这与 v46 对
   unavailable 的 fail-closed 语义冲突，新适配路径不能复用该 fallback。
5. `join_court_coordinates.py` 当前要求 court observation 与 tracklet 1:1，但只附加 shot 级
   `n_keypoints/n_sampled`，尚未保留逐 observation `h_source`。
6. `run_court_space_pipeline.py` 当前 stage 2 固定调用旧 court projector；直接替换会改变
   motion-only 默认链，因此本任务必须 opt-in。

## 最小结论

不把 v46 算法搬进 joiner。增加一个严格的逐帧 H 输入适配层，复用既有投影函数生成
court rows，再交给现有 checksum-bound join package builder。这样算法、投影、join 三层
职责分离，同时保持旧默认路径不变。

## 主要风险

- 全局帧号与 clip-local 帧号混用导致静默错投影；必须 exact-match 并失败关闭。
- 把 unavailable 最近邻填充会重新引入坏 H 作为 hard-looking 坐标；明确禁止。
- `outside` 与 `unknown` 混淆会诱导下游误判角色；必须保留两种状态。
- 只绑定 H JSONL、不绑定 v46 manifest，会丢失参数和安全声明 provenance。

## 实施与 rollout 证据

- 本地：joiner 定向测试 15 passed；v46 45 passed；courtstate 591 passed。
- test9 dry-run 双跑的 `tracklets_court.jsonl` 与 manifest 均逐字节一致。
- 5 场均通过 1:1 unique join key、实际 SHA256、advisory/gold/training/production/
  seal 标志复核：

| game | rows | inside | outside | unknown | anchored | flowed | held | output SHA256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| test5 | 2297 | 1793 | 504 | 0 | 75 | 2222 | 0 | `2206f03694297708d345c3511c4fc2e337ddacb0b8a23388e1373020bb93ccc0` |
| test6 | 2159 | 1926 | 233 | 0 | 296 | 1863 | 0 | `58b9529c284537187c8684394815d151fadc8d502a4b92131fac435e6e4e80e1` |
| test7 | 2271 | 2059 | 212 | 0 | 161 | 2110 | 0 | `5e3f69f9bc78ac44dcc70442d69cf4bb5bb1bac7f3190395c6c3d8471ea45d5f` |
| test8 | 2463 | 1997 | 466 | 0 | 123 | 2332 | 8 | `8f2f6a318e32bdc6a88bf1c6ff8ef9afbc646e459382318605d11859786ca671` |
| test9 | 2434 | 1615 | 819 | 0 | 126 | 2308 | 0 | `7dec8077442c11fcfef97357c4fac310b074e643d77ea50f36cd29f8f2d9495b` |

`outside` 只表示合法 H 投影后脚点越过 court margin，不解释为 referee，也不触发
identity/role 决策。五场 usable H coverage 为 100%，不等于 court 准确率或 Gold。
