# 窗口级联合匿名所有权求解器（2026-08-14）

## 做了什么

实现 handoff §0.6 要求的最小正确任务中的**纯函数层**，不调 IoU，不重跑 SAM2，不出新审核视频。

| 模块 | 合同 |
|---|---|
| `gate_human_player_seed.py` | 非人 seed 不能进身份池 |
| `window_joint_anonymous_ownership_solver.py` | 全体一对一 + hysteresis + dormant |
| `require_complete_window_decisions` | 完整闭区间物化，禁止 F170 截断 |

`test10_opened=false`。产物 advisory only，禁止生产晋升。

## 覆盖的 owner 失败模式（合成）

1. P08 类 hoop/billboard seed -> `non_player_or_unavailable`
2. 两人抢同一实例 -> 一人 assigned、一人 dormant，collision=0
3. P07/P10 单帧互换 -> hysteresis 挡住；连续确认后才允许换主
4. 远端无框 -> dormant，不偷邻人
5. 10 个身份 / 7 个真人实例 -> 不强配
6. expected tracker 与 assigned instance 不一致只增加 `tracker_consistency_conflicts`，
   `physical_identity_claimed` 仍为 false

## 实跑物化（F90–F177）

`outputs/test9-window-joint-ownership-video-v1/`：

- 输入：`outputs/gold-cba-test9/production-tracklets.jsonl` + bootstrap + `/Users/zhangwendong/Downloads/test9.mp4`
- 88/88 帧写出；每帧 9 个身份决策；P08 未进入身份池
- assigned=593、dormant=199、pending_hysteresis=92
- invariant：collision=0、forced=0、non_player=0、memory_conflict=0
- F171–F177 每帧 assigned=6，不再整板消失
- F172：P03=`t4`、P05=`t20`，没有两人同框
- `tracker_consistency_conflicts=242`：solver 已不再把 expected raw tracklet 当身份真值
- owner 已否决：观感明显差于 safety-gated hold 视频。solver 合同可留，
  但这版“丢掉 SAM、逐帧重分配 tracklet”的物化路线停止。

## 尚未做

- owner 目视复核新视频（尤其 P07@F122→t6、P05@F139→t20、P03@F156 传回 t4）
- appearance memory 的多帧 median 更新（当前用首框 HSV reference，冲突不写回）
- 接入全局 identity graph / named identity

旧双向视频继续 owner rejected，不能当 baseline。
