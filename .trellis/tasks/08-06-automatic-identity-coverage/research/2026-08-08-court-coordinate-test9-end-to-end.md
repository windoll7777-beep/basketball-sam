# Court 坐标 test9 端到端跑通（2026-08-08）

## 目的

court 评估（见 `2026-08-08-court-coordinate-pipeline-assessment.md`）确认方案可行后，
先在 test9 一场跑通端到端：远端 court-space pipeline → 拉回 → join → 回填 Gold，
验证合同后再扩 5 场。

## 1. 远端 court-space pipeline 跑通

bb198（RTX 3060 Ti，免密）上对 test9 跑 `run_court_space_pipeline.py`：

- 输入：`test9-input.mp4`（本地传，SHA256 `433744e6…`，4.5MB）+
  `production-chain-test9-20260804-202953/{tracklets,shots}.jsonl`（远端已有）+
  KaliCalib model `/home/d0ng/kalic/.../model_test.pth` + kali_assets `/home/d0ng/kali_assets`。
- 输出：`/home/d0ng/basketball-artifacts/court-space-test9-v1/`（已拉回本地
  `outputs/court-space-test9-v1/`）。
- 结果：tracklets=24，rows=2434（observation 守恒），identities=24，unassigned=0。
- court_H：1 shot，n_keypoints=45，n_sampled=6（homography 充分）。

## 2. court 坐标填充情况

`player_court_tracks.jsonl`（2434 行 == production-tracklets）：

- inside（有 court_x/court_y）：**1398**（57%）
- outside（court_x/court_y=None，court_region=outside）：**1036**（43%）

outside 是球员出画/场外/非场上人员——court_region 字段让"场外"显式区别于"没算"。

## 3. joiner 实现

新增 `join_court_coordinates.py`（纯函数 + checksum 绑定）：

- join 键 `(shot_id, tracklet_id, frame_idx)`；任一 tracklet 无 court 匹配 fail-closed。
- 输出 `tracklets_court.jsonl`：court_x/court_y（inside 数值 / outside None）+ court_region
  + homography provenance（court_h_n_keypoints/n_sampled）。
- manifest 固定 advisory_only/gold_eligible=false/test10_opened=false/competition=CBA。
- 5 个单测覆盖 inside/outside/缺失匹配/duplicate/test10/overwrite。

test9 join 产物：`outputs/court-space-test9-v1-joined/`（2434 行，inside1398/outside1036）。

## 4. role × court_region 初步分析（test9，样本少）

| role | inside | outside |
|---|---:|---:|
| player_candidate | 26 | 19 |
| non_player_candidate | 2 | 1 |
| unknown | 1 | 4 |

**单 court_region 不是干净的 role 信号**：球员 42% outside（出画/替补），裁判也 inside
（场上跑动）。与之前信号分析一致：单信号都不足，court_region 需与其他信号联合。
但 court_region 对 unknown（广告牌误检）有信号（4/5 outside，合理）。

## 5. 诚实边界

- test9 仅 3 裁判样本，role × court 统计无意义；需扩 5 场才有统计量。
- court 坐标本身是 advisory evidence，不是 role 标签；homography provenance 留作 confidence。
- 全程 `test10_opened=false`，未改 production 默认，远端只读+跑 pipeline（传了 test9.mp4）。
- 远端 basketball-sam 代码不是最新（HEAD 8899f55，本地 role 代码未同步），但不影响 court
  pipeline（court 代码远端有）。

## 6. 下一步

- test9 端到端合同已验证（pipeline→join→回填→测试全过）。扩到 test5-8 需：
  传各自 mp4 + 远端跑 pipeline + join（5 场 court 坐标齐后，role × court 才有统计量）。
- 归 07-14 court 任务还是本任务待用户决策。
