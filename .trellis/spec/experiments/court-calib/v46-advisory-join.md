# v46 逐帧 H advisory join 合同

## 1. Scope / Trigger

已有 `run_anchor_flow_court.py` 的逐帧 v46 H，需要把 tracklet bbox 脚点投影为 court
坐标并生成 checksum-bound advisory package 时使用。该路径仅 opt-in，不替换
`court_project_tracklets.py` 的默认代表 H 路径。

## 2. Signatures

```text
join_court_coordinates.py
  --tracklets PATH
  --v46-h court_H_anchor_flow.jsonl
  --v46-manifest manifest.json
  --output-dir NEW_DIR
  --game GAME
```

旧 `--court-tracks/--court-h` 模式继续保留；两种模式必须且只能选择一种。

## 3. Contracts

- v46 H 行必须有唯一非负全局 `frame_idx`、合法 `h_source` 和 3x3 finite
  non-singular H；`unavailable` 必须且只能配 `H=null`。
- tracklet 用 `(shot_id, tracklet_id, frame_idx)` 保证唯一，按全局 frame 精确取 H。
- 禁止 nearest-frame、representative-H 或 hold fallback。
- 可用 H 复用 `project_foot_to_court_status`；unavailable 输出坐标 null、
  `court_region=unknown` 并保留 `h_source`。
- v46 manifest 必须声明 `advisory_only=true`、`gold_eligible=false`、
  `test10_opened=false`。
- 输出 manifest checksum 绑定 tracklets、v46 H、v46 manifest 与
  `tracklets_court.jsonl`，并关闭 production/training。

## 4. Validation & Error Matrix

- 缺失/重复 frame、缺失/重复 tracklet join key → 写输出前失败。
- source 与 H nullability 不一致、H 非 3x3/非有限/奇异 → 失败。
- tracklet frame 无精确 H → 失败，不猜最近帧。
- 部分 unavailable → 合法 unknown；全部 observation unavailable → 失败。
- unsafe manifest 或输出目录已存在 → 失败。

## 5. Good / Base / Bad Cases

- Good：每个 observation 精确命中 anchored/flowed H，输出 inside/outside + source。
- Base：部分 nonlive observation 命中 unavailable，保留 unknown 后继续。
- Bad：拿相邻帧 H 填 unavailable，或把 outside 当 unknown/裁判证据。

## 6. Tests Required

- 精确 frame 投影与 h_source 透传。
- unavailable、缺帧、重复帧、重复 join key、非法/奇异 H、unsafe manifest。
- 全 unavailable 拒绝且不创建输出目录。
- checksum、拒绝覆盖、双跑逐字节一致。
- 原 v46 45 单测、joiner 测试和 `courtstate` 全回归。

## 7. Wrong vs Correct

```text
Wrong:  unavailable -> 最近 H -> 看似完整坐标 -> 下游误作强约束
Correct: unavailable -> null/null/unknown + provenance -> 只作 advisory
```
