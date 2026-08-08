# Court 坐标管线现状评估（2026-08-08）

## 目的

role 拒识信号分析（见 `2026-08-08-role-signal-separation-analysis.md`）证明 court 坐标是
role 拒识（裁判/场边位置）+ 全局身份图 + 坐标输出的共享前置缺口。本笔记评估补 court 坐标
的可行性与工作量。

## 1. 管线已存在且成熟

项目有完整 court-space 端到端编排器：

- `courtstate/experiments/hota_eval/run_court_space_pipeline.py`：端到端编排器（motion-only，
  fail-closed）。输入 `--video` + `--tracklets` + 可选 `--shots`/`--model`，产出
  `player_court_tracks.jsonl`（场上坐标时序）+ `court_H.jsonl`（homography）。
- `court_project_tracklets.py`：核心 court 投影（需 KaliCalib `model_test.pth`）。
- `court_kalman.py` / `court_h_temporal_smoothing.py`：H 时序平滑。
- 对应测试：`test_run_court_space_pipeline.py`、`test_court_h_temporal_smoothing.py`。
- 编排器有完整合同：FORBIDDEN_ENV_TOKENS（禁 appearance/ReID 注入）、每 stage sha256、
  输出目录已存在拒绝覆盖、相同输入双跑逐字节一致。

## 2. 5 场 Gold 从未跑过 court 坐标

5 场 Gold 的 `component_tracklets.jsonl` 的 `court_x/court_y` 全 `None`——Gold 绑定时没接
court-space pipeline。court-space 唯一产物 `outputs/court-space-smoke/` 跑在 **bb198 远端的
`production-chain-5`**（`/home/d0ng/basketball-artifacts/`），**不是 5 场 Gold 视频**。

homography 产出格式（court_H.jsonl 一条）：每 shot 一个 3×3 H 矩阵 + keyframes +
n_keypoints（实测 production-chain-5 shot1：H 9 值、n_keypoints=49、n_sampled=6）。

## 3. 补 court 坐标的工作量与依赖

要在 5 场 Gold 上补 court 坐标，需：

1. **每场 Gold 的视频**：test5–9 的 mp4（test9 在 `~/Downloads/test9.mp4` 已确认；其余待查）；
   test3/4 无 production-tracklets，court 也无法跑（同 role 缺口）。
2. **每场 Gold 的 tracklets**：`production-tracklets.jsonl`（test5–9 有）。
3. **shots**（镜头分段）：Gold 包有 `shot_id` 字段（每场有），可作 shots 输入；或让 pipeline
   的 `detect_shots` 自动产。
4. **KaliCalib model**（`model_test.pth`）：homography 标定模型，需确认在本地或 bb198。
5. **GPU**：pipeline 默认 `--device cuda`。court 投影可能需 GPU（KaliCalib 推理）；本地无 GPU
   则需 bb198 远端跑（artifact 根 `/home/d0ng/basketball-artifacts`）。

工作量评估：**中等物化任务**——每场跑一次 court-space pipeline（GPU），产 court_H +
player_court_tracks，再写一个 joiner 把 court 坐标回填到 Gold component_tracklets 并
checksum 绑定。不是小步，涉及 GPU/远端/model 定位。

## 4. 相关 Trellis 任务（已 in_progress）

- `.trellis/tasks/07-14-court-coordinate-association/`（球场坐标关联）——in_progress
- `.trellis/tasks/07-14-court-region-player-filter/`（球场区域 player 过滤）——in_progress

court 坐标是已规划工作；本任务（08-06 automatic-identity-coverage）消费它作 role/identity
前置。补 court 坐标应归到那两个任务还是本任务，待用户决策。

## 5. 约束

- SESSION_HANDOFF §7 Phase D：身份图稳定后再附坐标（最终坐标输出验收）；但 §7 A3 允许
  可靠 court 作软证据提前进 identity graph。
- court missing 不能当负证据（§7 C/D）；homography confidence/可见区域/脚点来源必须留
  provenance。
- 本评估不动代码、不碰 test10；`test10_opened=false`。

## 6. 建议下一步（待用户决策）

- 选项 a：先定位 KaliCalib model + 确认 test5–9 视频齐全，再决定本地 vs bb198 跑。
- 选项 b：court 坐标归属 07-14 任务，本任务只消费；先切去补 court，再回来做 role 拒识。
- 选项 c：先在小范围（1 场，如 test9）跑通 court-space + 回填 Gold，验证 join 合同，
  再扩 5 场。

## 7. 实测关键事实（2026-08-08 补）

- **test5–9 视频全在本地** `~/Downloads/`（5 个 mp4，4.5–10 MB）——✓ 可跑。
- **KaliCalib 权重在 bb198 远端**：`court_project_tracklets.py` line 52 默认
  `CP_MODEL=/home/d0ng/kalic/2022-winners-camera-calibration-challenge/models/model_test.pth`，
  本地无此权重（`weights/` 在 .gitignore，本地只找到 GTA/JNR 的无关权重）。
- **court_calib 代码齐全**（`courtstate/experiments/court_calib/kali_*.py` 一套），但推理需
  KaliCalib model + GPU，二者都在 bb198。
- **结论：补 court 坐标必须在 bb198 远端跑**（pipeline 默认 `--device cuda` + KaliCalib model）。

### 7.1 远端跑的前置（待用户确认）

1. bb198 可连性（SESSION_HANDOFF §11.4：`ssh -o BatchMode=yes bb198`，RTX 3060 Ti，
   artifact 根 `/home/d0ng/basketball-artifacts`）。
2. test5–9 视频/tracklets 需传到 bb198（或 artifact 根已有）。
3. 远端跑 court-space pipeline（每场一次，GPU）。
4. 拉回 court_H + player_court_tracks。
5. 写 joiner把 court 坐标回填 5 场 Gold component_tracklets + checksum 绑定。

工作量：**跨远端物化，非小步**。建议先在 1 场（test9）跑通端到端（含 join + 回填 + 校验），
确认合同后再扩 5 场。归 07-14 court 任务还是本任务待用户决策。

### 7.2 bb198 实测（2026-08-08，只读）

- **bb198 可连**（hostname d0ng，免密），GPU RTX 3060 Ti 8GB（7.8GB 空闲）。
- **KaliCalib model 在**：`/home/d0ng/kalic/.../model_test.pth`（58MB）。
- **artifact 根 test5–9 freeze + production-chain 齐全**：
  `cba-test{5,6,7,8,9}-freeze-v1` + `production-chain-test{5,6,7,8,9}-*`。
- **production-chain-test9 实测**：只有 `tracklets.jsonl` + `shots.jsonl`（检测/跟踪前置产物），
  **无 court_H / player_court_tracks**——court-space pipeline 未在 test5–9 跑过。

### 7.3 确定的工作量

- ✓ 视频（本地 + 远端）、tracklets/shots（远端 production-chain）、KaliCalib model、GPU 全就绪，
  **无需传文件**。
- **待做**：
  1. 远端对 test5–9 各跑一次 `run_court_space_pipeline.py`（用 production-chain 的 tracklets/shots
     + 本地或远端视频 + KaliCalib model + GPU），产 court_H + player_court_tracks。
  2. 拉回产出。
  3. 写本地 joiner：court_H + player_court_tracks → 回填 5 场 Gold component_tracklets 的
     court_x/court_y + checksum 绑定 + homography confidence provenance。
- 建议 **先 test9 一场跑通端到端**（远端 pipeline → 拉回 → join → 回填 → 校验），合同确认后
  再批量 5 场。归 07-14 court 任务还是本任务待用户决策。
