# Hold 身份状态机进度（2026-08-14，交给下一任）

> owner 最新目视：**v11 仍疯狂闪框**。机器计数改善 ≠ 观感通过。
> 对照基线仍是 `outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4`。
> `test10_opened=false`。不要覆盖 v2，不要再走 joint-ownership 逐帧重分配路线。

## 1. 这一轮实际做成了什么

把 owner 点名的六条规则收成纯函数，并写了合成测试。这是可复用合同，不是已修好的视频。

| 文件 | 作用 |
|---|---|
| `gate_human_player_seed.py` | 非人 seed 不进池 |
| `hold_window_identity_assignment.py` | 换窗继承最早 ID；最后一窗未链接不新发号 |
| `hold_merge_policy.py` | 合框/残留框辅助（状态机已不再用 occupants 互删） |
| `contact_identity_reacquire.py` | 两个人形分开后才一对一接回 |
| `hold_identity_state_machine.py` | 组合上面几条的逐步帧状态机 |
| `test_hold_identity_state_machine.py` | 10 个合成测试，当前全绿 |
| `run_hold_identity_state_machine_video.py` | 用状态机物化 test9，输出 v9/v10/v11 |

相关 hold 单测（gate / window assign / merge / reacquire / state machine）本地绿。
未跑完整 `courtstate` 758 套。

## 2. owner 已确认的身份事实（不要再猜）

- 最好看的基线是 **hold v2**，不是 joint-ownership、不是 bidirectional SAM。
- P14/P15 = late2 未链接原子被错发新号。应 pending，不新发。
- P09 = early-8 白人，与 late1-3 是同一人；**不能**变成 P12。
- P11 = basket-8 篮板/裁判/非球员，**永远不要画**。
- P01 = cream / basket-9 / late1-8。
- P03 = basket-1，F140–150 最后分开约 `(421,294)–(486,467)`。
- P01/P03 接触后检测器常塌成一个实例；没两个分离人形时不能诚实拆开。
- 虚线框禁用。框必须来自会动的人，不能钉死在地板上。
- 不要为了凑满 10 人发号。

pipeline 链接缺口（`outputs/test9-safety-gated-atom-pipeline-v2/report.json`）：

- early-8 **没有**链到 basket（所以 P09 在 basket 窗没有 atom）。
- late1-3 **没有**链自 basket；runner 里写了 owner 确认边 `early-8 → late1-3`。
- late2-1 / late2-8 未链接 → 禁止 P14/P15。
- basket-8 未链接，曾被 mint 成 P11；现用 board/role_reject 拒绝。

v2 画面上的 P 号 **不是** `early-N = PN`。runner 用 `EARLY_DISPLAY` 把 sequential mint 映回 v2 词汇（early-8→P09，early-2→P03，early-10→P02 …）。这只是显示对齐，不是 Gold。

## 3. 被否决 / 不要再走的路

| 产物 | 结论 |
|---|---|
| `outputs/test9-bidirectional-sam-ownership-video-v1/` | owner rejected |
| `outputs/test9-window-joint-ownership-video-v1/` | owner rejected：丢掉 SAM 连续外形，逐帧重分配 tracklet |
| hold v3–v8 补丁片 | 局部改 mapping / 擦 P11 / 跟 P09，没有整体状态 |
| hold v9 | 满场闪（单帧位移门 + 邻人 last box 互删） |
| hold v10 | 计数好一点，F101–130 仍接近整板空白 |
| hold v11 | 机器 isolated_off 下降、F90–110 有 10 框；**owner 仍说疯狂闪** |

不要：

- 再调一个 IoU 阈值当主修复。
- 再对 raw tracklet 做 Hungarian 全场重分配当主视频。
- `git reset --hard` / `git clean` / 覆盖别人未提交改动。
- 打开 test10。
- 覆盖 `outputs/test9-safety-gated-anonymous-video-v2/`。
- 动 `.trellis/tasks/08-07-basketball-director-design/`。
- 为了减少闪而伪造框或新发 ID。

## 4. 闪烁根因（已部分验证，尚未修到 owner 可接受）

状态机合同测的是“该不该认人”。视频闪是**渲染策略**：`pending` / 单帧不合格 = 立刻不画。

已用数据对过：

1. **单帧位移 < 1.5px 当静止**（v9）。站着的人会被擦框。已改成：只有观察 ≥8 帧且生涯位移仍 <1.5 才拒。
2. **邻人 last box 中心落到别人框 → 整组 pending_merge**（v9/v10）。F101 附近 SAM 仍有 8–10 个合理人框，drawn=0。已改成：有自己 atom 的人不再当别人的 claimant；去掉 `decide_held_box(occupants=...)`。
3. **`_reasonable` 几何门**仍会单帧丢掉某些 SAM 框（过大/过小），造成该 ID 闪一下。
4. **换窗** F111 从 early 的 10 框掉到 basket 的 4 框，因为只画当前 active window 的 atom；early-8 在 basket 无 atom，P09 直接没了。
5. **没有画框 hysteresis**。atom 缺 1 帧 mask / 1 帧几何不合格，框就消失。v2 则是“有 mask 就画这个 atom”，所以稳。
6. runner 还把 **player tracklet** 当无 atom 候选喂给 reacquire。这可能让 ID 在 SAM 框和 tracklet 框之间跳，看起来也是闪。

机器侧 v11（不能拿来反驳 owner）：

- P11=P12=P14=P15=0
- P09=82，P03=221，P04=148
- F90–F110 每帧 10 框；F111–F130 约 4–8 框
- isolated_off 大多 0–2
- 仍有 28 个完全空帧

owner 说仍疯狂闪，所以主问题还在渲染时间轴，不在那 10 个合成测试。

## 5. 建议下一任先做的最小正确修复

不要再开 v12 补丁循环。先证明“闪”来自哪一层。

1. 写一个 **不画视频** 的诊断：逐帧列出
   - 当前 window 每个 atom 的 SAM box 是否存在、是否 `_reasonable`
   - 状态机对该 ID 的 status/reason
   - 最终是否画出
   对 F90–F130、F171–F182 打表。空帧和 isolated_off 必须对上 reason。
2. 渲染合同改成接近 v2：
   - 身份只决定 **这个 atom 叫什么号、可不可以画**；
   - 只要该 ID 的 atom 本帧有合格人框，就画这个框；
   - 不要因为邻人、单帧位移、reacquire 失败而把已有 atom 框抹掉；
   - 隐藏框需要连续 N 帧（建议 3）证据，不要单帧擦除。
3. 合框规则只作用于 **同一个当前实例被两个 ID 争**；有自己 atom 的人保持自己的框。
4. 先不要把 tracklet 当第二套画框来源。SAM atom 足够稳时，tracklet 只做诊断。
5. 测过诊断表，再只出 **一支** 新片对比 v2。目录用新版本号，不覆盖旧 outputs。

成功标准是 owner 目视不再满场闪，且 P11/P12/P14/P15 仍不出现。机器 isolated_off 下降不是验收。

## 6. 复现

```bash
cd /Users/zhangwendong/basketball-sam
.venv/bin/python -m pytest \
  courtstate/experiments/hota_eval/track_atoms/test_hold_identity_state_machine.py \
  courtstate/experiments/hota_eval/track_atoms/test_hold_window_identity_assignment.py \
  courtstate/experiments/hota_eval/track_atoms/test_hold_merge_policy.py \
  courtstate/experiments/hota_eval/track_atoms/test_contact_identity_reacquire.py \
  courtstate/experiments/hota_eval/track_atoms/test_gate_human_player_seed.py \
  -q

# 当前仍闪的片子（advisory）
# outputs/test9-safety-gated-anonymous-video-v11/test9-window-owner-hold-state-machine-h264.mp4

# 对照
# outputs/test9-safety-gated-anonymous-video-v2/test9-window-owner-hold-h264.mp4
```

源视频：`/Users/zhangwendong/Downloads/test9.mp4`
tracklets：`outputs/gold-cba-test9/production-tracklets.jsonl`
mask：`outputs/test9-same-anchor-segments-v1/{early,basket}`、
`outputs/test9-late-anchor-boxonly-v3/{late1,late2}`
链接：`outputs/test9-safety-gated-atom-pipeline-v2/report.json`

## 7. 硬约束（抄自 SESSION_HANDOFF §0）

Python 只用 `.venv/bin/python`。不确定身份保持 pending。advisory only。
GPU 失败不得静默 CPU。未经要求不要 push。
