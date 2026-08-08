# court anchor-flow 标定 pipeline

## 背景

KaliCalib 对 CBA 机位的逐帧 H 估计存在**间歇性跳变**：同一 shot 内好帧与坏帧的
H 差 100–190px，坏帧遍布全片（非集中在某段）。`court_project_tracklets.py` 默认
路径（KaliCourtEstimator + RANSAC，CP_SAMPLE 取代表帧）在这种噪声下产出的 H 不稳。

经多轮实验（记录在 `08-06-automatic-identity-coverage/research/2026-08-08-court-*.md`
与 `/tmp/auto_anchor.py`），验证了一条新方法在 test9 / test6 两场的全场镜头段都
贴合稳定、不乱跳：

> **自动选最佳锚帧 + 稠密光流双向递推 + 质量加权检测融合**

- 自动选锚：扫描 shot 内帧，选内点最多 + 内点中位残差最小的帧当锚（不固定
  frame0，避开"开头镜头没对准全场"的失败，test6 即此案例）。
- 光流递推：锚帧向 shot 两端用稠密光流（goodFeaturesToTrack + LK + RANSAC 单应 W）
  递推 H，前向 `H=W@H_prev`、后向 `H=inv(W)@H_prev`。保证相邻帧连续、无离散跳。
- 质量加权融合：每帧用 KaliCalib 重估 H_det，按内点残差质量分做比例校正
  （好帧纠 5–15%，坏帧纠 <1%），持续把光流漂移往回拉，但不让坏帧拉飞。
- 没有完整场地的段（球员特写/观众席）→ 该帧 H 失效，标记 `court_region` 外，
  不污染全场（test6 开头球员特写即此，max 2245px 尖刺只在这种边界段）。

## 目标

1. **纯函数模块** `anchor_flow_court.py`（numpy/cv2，可单测，KaliCalib 检测依赖反转
   注入）：自动选锚 + 光流双向递推 + 质量加权融合 → 逐帧 H + provenance。
2. **CLI 渲染入口**：视频 → 画线视频 + 逐帧 H jsonl（带 provenance）+ 抖动诊断。
3. **单测**覆盖纯函数逻辑：选锚、前/后向递推、融合权重、fail-closed、确定性。
4. **test9/test6 回归**：正式版渲染视频中段贴合稳定，与 `/tmp/auto_anchor.py`
   实验脚本效果一致（画线贴合、不乱跳）。

## 非目标（本任务不做）

- 接入 `court_project_tracklets.py` pipeline（归后续 court 接入任务）。
- 扩 test5–8 批量产坐标。
- 接 `join_court_coordinates.py` 产 tracklets_court。
- 进 production 默认路径。

## 合同对齐

- `h_source` provenance：沿用 h-temporal-smoothing 合同的 `sampled|interd |
  representative_fallback`，**新增** `anchored`（锚帧原始拟合）、`flowed`（纯光流
  递推无可用检测）、`fused`（光流 + 检测融合）。
- **fail-closed**：shot 内无任何可用锚帧（所有帧检测内点 < min_inliers 或残差超
  门）→ 返回 `status=no_valid_anchor`，逐帧 H 标 None + `h_source=unavailable`，
  不编造 H（与 court-space-pipeline "H 全 null → exit 2" 语义对齐）。
- **确定性**：无随机、无时间戳、按 frame_idx 稳定排序；相同输入双跑逐字节一致。
- **依赖反转**：KaliCalib 检测作为 `detect_fn(frame)->dict[kp_idx]=(x,y)` 注入；
  核心估计函数纯 numpy/cv2，可在无 GPU 环境 pytest。

## 约束（SESSION_HANDOFF）

- Python 一律 `.venv/bin/python`（本地测试）；远端推理用 bb198 `/home/d0ng/venv/bin/python`。
- **test10 严格密封**：`test10_opened=false`，模块代码不得含 test10 路径/常量。
- 产物 `advisory_only=true`、`gold_eligible=false`、不接 production 默认。
- 路径走 argparse/env，不硬编码 `/Users/...` 或 `/home/d0ng/...`。
- 不 `git reset --hard` / `git clean` / 覆盖他人产物 / 擅自 commit。

## 验收

- [ ] 纯函数单测全过（`.venv/bin/python -m pytest`）。
- [ ] test9 / test6 正式 CLI 渲染视频中段贴合稳定，与 `/tmp/auto_anchor.py` 一致。
- [ ] 逐帧 H jsonl 带 provenance（`anchor_frame` / `h_source` / `inliers` /
      `reprojection_err_px`）。
- [ ] fail-closed：构造"无可用锚帧"输入，返回 status 不编造 H。
- [ ] 确定性：相同输入双跑逐字节一致。
- [ ] 全程 `test10_opened=false`，未改 production 默认，未碰 test10。

## 下一步（本任务之后）

方法固化 + 回归通过后，再开新任务接入 court_project（作为每 shot 的逐帧 H 估计器，
opt-in），并扩 5 场产 court 坐标。
