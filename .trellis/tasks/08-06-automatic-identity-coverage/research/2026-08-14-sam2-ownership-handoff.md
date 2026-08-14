# SAM2 遮挡所有权实验交接（2026-08-14）

## 结论

本轮证明了“风险窗口批量 SAM2 + fail-closed 所有权 guard”在工程速度上可行，也能阻止一部分
SAM mask 沿邻人平滑漂移；但尚未解决真人身份连续性。owner 已否决最后的双向审核视频，禁止晋升。

`test10_opened=false`。team/jersey 均关闭；所有身份为 anonymous；所有产物 advisory only。

## 已实现代码

- `aggregate_anonymous_risk_events.py`：合并风险事件。
- `batch_sam2_risk_events.py`：跨身份合并重叠窗口，限制 batch/window/object 数。
- `online_sam_tracker_ownership_guard.py`：预期 tracklet 校验、冲突首帧拒绝、一次性 reseed、冻结 memory。
- `bootstrap_sam_tracker_ownership.py`：高支持、高 IoU、一对一 bootstrap；证据不足 pending。
- `run_batched_sam2_reseed.py`：远端批量 SAM2 执行器。
- `run_tracker_box_reseed_sam2.py`：冲突后用预期 tracker box 重新 image-seed，再双向传播。
- `resolve_bidirectional_sam_ownership.py`：forward/backward 候选、expected-vs-competing margin、tracker fallback/dormant。
- 其余 anonymous atom、appearance memory、part appearance、gap rescue、duplicate ownership、impure atom split
  模块均有对应单测，仍为实验构件，未接 production default。

## 关键实跑证据

| 产物 | 结果 | 判断 |
|---|---|---|
| `outputs/test9-online-sam-tracker-guard-p02-p04-v2/report.json` | P02 F101、P03 F145、P04 F141 首次拒绝；0 identity transfer | guard 合同成立 |
| `outputs/test9-sam-tracker-bootstrap-basket-v1/report.json` | 9/10 注册，object8 pending | 不强配成立 |
| `outputs/test9-online-sam-tracker-guard-basket-10p-v2/report.json` | 14 reseed episode，0 transfer | 事件触发成立 |
| `outputs/test9-sam2-risk-batches-basket-v1/report.json` | 14 signals→10 events→4 batches | 批处理成立 |
| `outputs/test9-sam2-batched-reseed-v1/` | 约 13.2 GPU 秒 | 旧 mask reseed 会重复漂移，不晋升 |
| `outputs/test9-tracker-box-reseed-sam2-v1/` | 约 12 GPU 秒 | 反向传播仍会穿过长遮挡换人，不晋升 |
| `outputs/test9-bidirectional-sam-ownership-validation-v1/report.json` | 210 帧；相对 expected raw tracker 0 accepted conflict | 仅 tracker-consistency，不是真人 Gold |
| `outputs/test9-bidirectional-sam-ownership-video-v1/` | owner 发现 F172/P05→P03、P07/P10瞬切、漏框、P08非人 | owner rejected |

远端 SAM2：`bb198`，Python `/home/d0ng/venv/bin/python`，需
`PYTHONPATH=/home/d0ng/sam2`；checkpoint
`/home/d0ng/sam2/checkpoints/sam2_hiera_base_plus.pt`。禁止静默 CPU fallback。

## owner 发现与真实原因

### F172 画面只剩少量框

审核视频拼接使用的 forward archive 是 F90–F170。F171–F177 只有 postbox batch 中的少数对象有 mask，
其他对象没有候选，因此大量框消失。这是 materialization coverage bug；该视频不是完整管线效果。

### P05 变 P03、P07/P10 瞬时互换

resolver 逐对象逐帧做局部选择，并把 expected raw tracklet 当所有权真值。raw tracklet 遮挡后可能已经串人；
而局部 resolver 没有全体身份的一对一占用、外观池 hard conflict、跨帧稳定期，所以会出现局部候选短暂获胜。
机器的 0 wrong-owner 仅表示没有违背其 raw-track proxy，不能证明没串真人。

### P08 是篮筐/广告牌

SAM2 只分割 prompt 指向的对象，不负责确认它是不是球员。初始 seed 缺 player/pose/role gate，稳定假 mask
也会进入匿名池。必须在人格化/身份化前 fail closed。

## 下一步唯一优先实现

实现 `window_joint_anonymous_ownership_solver`（名字可调整）：

1. frame/window 内一次收集所有候选，不再逐 identity 独立 resolve；
2. seed 先过 player detection、pose containment、court advisory/role reject；非人保持 unavailable；
3. 构造 identity×instance cost：motion、visible-mask appearance、frozen clean memory、SAM direction consistency；
4. hard constraints：one-to-one、cannot-link、同实例不能双占、冲突不得更新 memory；
5. Hungarian/min-cost-flow 加显式 reject/dormant；不得为了凑满 10 人强配；
6. 加 hysteresis：需要连续多帧和足够 margin 才能换 owner；短暂竞争保持原 owner 或 pending；
7. 完整物化 F90–F177 所有对象，先做 machine invariants，再由 owner 看视频；
8. 指标分开写：tracker consistency、physical-owner review、coverage、dormant、false human seed。

不要继续做：调单个 IoU 阈值、全片预跑 SAM2、让 SAM mask 单独决定 identity、用 raw tracklet proxy 宣称真人零错。

2026-08-14 续：纯函数 `gate_human_player_seed` 与
`solve_window_joint_anonymous_ownership` 已落地，并已用完整 F90–F177 production
tracklets 物化 `outputs/test9-window-joint-ownership-video-v1/`。旧双向视频仍 owner
rejected。下一步是 owner 看新视频，不要把 tracker-consistency 或机器 invariant 写成真人零错。

## 接手命令

```bash
cd /Users/zhangwendong/basketball-sam
git status --short --branch
git log --oneline -8
git rev-parse HEAD
.venv/bin/python -m pytest -q courtstate
python3 ./.trellis/scripts/task.py validate 08-06-automatic-identity-coverage
```

先读 `SESSION_HANDOFF.md` 第 0、0.5、0.6、1、2、3、13、17 节与本文。不要打开任何 test10 路径。
