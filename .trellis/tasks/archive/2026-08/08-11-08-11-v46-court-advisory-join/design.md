# v46 court advisory join 技术设计

## 边界

采用最小适配，不修改 v46 核心：

```text
v46 per-frame H jsonl + v46 manifest
             |
             v
strict loader / validator
             |
             v
existing project_foot_to_court_status(tracklet bbox foot)
             |
             v
per-observation court rows with h_source
             |
             v
existing checksum-bound join package builder
```

默认 `court_project_tracklets.py` 的代表 H / `CP_H_SMOOTH` 路径不变。新路径必须由
独立 CLI 参数或 env 明确启用，避免把 advisory 实验替换成 production 默认。

## 输入合同

### v46 H JSONL

每行：

- `frame_idx`: 非负且唯一的全局视频帧号；
- `H`: `3x3` finite 数组或 null；
- `h_source`: `anchored|flowed|interpolated|held|unavailable`；
- `inliers`、`reprojection_err_px`: provenance，不参与身份决策。

一致性：`unavailable` 必须配 `H=null`；其他 source 必须配合法 H。输入按
`frame_idx` 规范化排序，重复 frame 失败。

### v46 manifest

必须验证 `advisory_only=true`、`gold_eligible=false`、`test10_opened=false`，并绑定
其 SHA256。不得依据路径名猜版本或安全状态。

## 投影合同

- 以 tracklet 行的全局 `frame_idx` 精确查 H，不做 nearest/hold/fallback。
- 可用 H 调用现有 `project_foot_to_court_status`。
- unavailable 输出 `(null, null, unknown)` 并透传 `h_source=unavailable`。
- `outside` 表示已用合法 H 投影且脚点越出 court margin；它不等于 missing H。
- 输出保留原 tracklet 行，不改身份字段，不删除 outside 行。

## Join 与 provenance

扩充 joiner 的 H provenance 为逐帧来源友好的字段，至少保留 `h_source`，并在 manifest
绑定 v46 H 和 v46 manifest。旧 shot-level `n_keypoints/n_sampled/ref_frame` 输入继续兼容。

## 失败与回滚

- schema、checksum、安全标志、frame 对齐或 H 数值不合法：写输出目录前失败。
- 部分 unavailable：合法输出并计数。
- 全部 unavailable：失败，避免生成看似成功的全空坐标包。
- 输出目录存在：拒绝覆盖。
- 回滚只需不启用新 opt-in；旧默认路径不受影响。

## 五场 rollout

先用合成 fixture 完成合同测试，再对 1 场开发数据 dry-run；核对 1:1 行数、source 分布和
坐标 coverage 后，才扩到其余 4 场。每场使用新目录，失败不覆盖或修改前一场产物。
