# v46 court advisory join 接入

## Goal

把已固化的 v46 逐帧 homography 作为显式 opt-in 来源接入 court 坐标投影与
`join_court_coordinates.py`，为 5 场开发数据生成版本化
`tracklets_court.jsonl`。产物只作为 role/identity 的 advisory 证据，不改变任何
production 默认行为。

## Background

- v46 已在 `anchor_flow_court.py` 固化并完成 8 场回归；本任务不再调整其算法或参数。
- `run_anchor_flow_court.py` 当前输出逐帧 `frame_idx/H/h_source/inliers/
  reprojection_err_px`，但不带 `shot_id`，也不直接投影 tracklet bbox。
- `court_project_tracklets.py` 已定义 bbox 脚点到 court cm 的投影语义，但当前 H 来源仍是
  KaliCalib 代表帧或旧时序平滑。
- `join_court_coordinates.py` 已提供 checksum-bound、拒绝覆盖、1:1 join 的 advisory
  package builder；当前只接受已经包含 court 坐标的 observation rows 和 shot 级
  `court_H.jsonl` provenance。

## Requirements

1. v46 只能通过显式 opt-in 输入启用；未启用时现有 court projection 默认输出必须保持
   逐字节兼容。
2. 逐帧 H 以视频全局 `frame_idx` 对齐 tracklet observation；shots 只提供 live/nonlive
   边界和 provenance，不允许用 shot 内局部帧号猜测。
3. `H=None` 或 `h_source=unavailable` 必须输出 `court_x=null`、`court_y=null`、
   `court_region=unknown`，不得回退到代表 H、最近 H 或其他推测值。
4. `anchored|flowed|interpolated|held` 的 H 可以投影，但必须逐 observation 透传
   `h_source`；下游只能将其作为置信 provenance。
5. 坐标投影复用 `project_foot_to_court_status` 的 bbox 底中点、球场边界和 outside 语义，
   不复制一套不同算法。
6. 输入必须校验 frame 覆盖、唯一性、H 形状/有限值和 manifest 安全标志；缺失或冲突
   失败关闭。部分 unavailable 是合法降级，整场无可用 H 则失败。
7. package manifest 必须 checksum 绑定原 tracklets、逐帧 v46 H、v46 manifest 和坐标行，
   并固定 `advisory_only=true`、`gold_eligible=false`、
   `production_change_allowed=false`、`training_allowed=false`、
   `test10_opened=false`。
8. 5 场输出必须进入全新版本目录，禁止覆盖既有产物；遍历和 JSON 序列化稳定，双跑
   逐字节一致。
9. 密封数据不打开、不读取、不枚举、不运行；本任务只处理已授权开发场次。
10. 保留 `unknown/pending/uncertain` 身份边界；court 不产生 merge/cut/role/name 决策。

## Acceptance Criteria

- [ ] 新增纯函数/适配层单测覆盖：可用 H 投影、unavailable 保持 unknown、缺帧、重复帧、
      非法 H、部分可用、全不可用、稳定排序和确定性。
- [ ] 现有 `test_anchor_flow_court.py` 45 项继续全绿。
- [ ] 现有 court projection/joiner 测试继续全绿，未启用 opt-in 时行为不变。
- [ ] 5 场均生成新的 `tracklets_court.jsonl` 与 checksum-bound manifest；逐场报告总行数、
      inside/outside/unknown、各 `h_source` 数量和 usable coverage。
- [ ] 每场 tracklet join key 1:1 完整，无静默丢行或补行。
- [ ] 所有输出 manifest 均声明 advisory/gold/training/production/test-seal 标志。
- [ ] `.venv/bin/python -m pytest -q courtstate`、`git diff --check` 和本任务 Trellis validate
      全部通过。

## Out of Scope

- v46 精度调参、v47 或其他新光流实验。
- KaliCalib 重训、微调或阈值放宽。
- 修改 production 默认 pipeline。
- court hard constraint、自动 role/team/number/identity 决策。
- 任何密封数据操作。
