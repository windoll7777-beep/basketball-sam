# Basketball-SAM 会话交接（2026-07-20）

> 本次会话在 MacBook-Pro-5（本机）通过 SSH 远程推进，产出已分散落到 bb3 仓库与 bb198 产物库。
> 本文档浓缩全部上下文，供 bb3 上的新会话接续。

## 一句话现状

R9 生产验收已收口：**生产保持 motion-only 保守关联（零 false merge）**，三条外观增强路线全部证伪。
当前在进行**号码锚定身份实验**（用户提出的"类人认知"架构的关键线索层）：球衣 crop 已提取完毕，
卡在 VLM 调用通道未选定。

## 机器与网络（重要，踩过坑）

- **bb3 = 本仓库所在 Mac**：`zhangwendong@10.126.126.2`（EasyTier 组网 IP，密码 `qpw[`）。
  它也曾出现在局域网 `192.168.0.187`，但会上下线。
- **bb198 = GPU 运行机**：`d0ng@192.168.22.198`（密码 `qpw[`），RTX 3060 Ti 8G，
  `/home/d0ng/.venv/bin/python`（有 cv2/torch/ultralytics/boxmot）。
  约束：GPU 串行；CPU 任务 `taskset -c 0-3 nice -n 10`；**不要动 EasyTier**；网络偶发断连，
  长任务用 nohup/systemd 启动。
- **10.126.126.3 是陷阱**：现在是 MacBook-Pro-5 本机 VPN 接口（utun12）的地址，不是 bb3。
- bb3↔bb198 可用 key 免密互 scp（bb3 上 `Host bb198` 已配好）。

## 分支与最近提交（feat/rfdetr-bytetrack）

- `e4faaf7` analyze_overlap_track_churn 输出 diagnostic_events（事件级清单）
- `51cbc82` build_overlap_jump_review.py（事件级匿名审核包生成器）
- `9472802` classify_event_crops.py（被否决的 person 预筛，存档）
- `6640eaf` CBA 盲审 GT + 掩码实验 + R9 收尾笔记（docs）
- 待提交：`SESSION_HANDOFF.md` 更新 + `extract_jersey_crops.py` + `read_jersey_numbers.py`
  + `filter_blind_review_cba.py`（本机 /tmp/r9_event_review/ 下，需 scp 过来入库）

## 冻结的 GT（人工答案，全部带校验）

1. **跳变事件 GT v2**（73 个 online-ReID 跳变事件，reviewer d0ng 两轮确认）
   `bb198:/home/d0ng/basketball-artifacts/reid-production-r9/e4faaf7/overlap-events/historical-500/jump-review/event-identity-gt-v2.jsonl`
   SHA `0d8593f740cd71e5374ab9c0b860d557f32224ed19787e79f90ead6f1f9928d0`
   分布：3 same / 2 different / 27 lost / 41 ghost —— **93% 的跳变不是换人而是飘走**。
2. **盲审 GT v1（CBA）**（110 项里 109 项已标，21 same / 69 different / 19 uncertain）
   `bb198:/home/d0ng/basketball-artifacts/reid-production-r9/8e6c0d5/blind-review/blind-review-gt-cba-v1.jsonl`
   SHA `b3d79c983707337b8da2f87c7d05d9674f11a83b6f4d2626d5d6c942f1f37672`
   Game B pair 指标：A 与 B 判定完全一致；precision 1.000、recall 0.211（87 项可评估）。
   注意：FIBA（Game C）按用户决定本轮不审，跨赛证据缺口已记录。

## 已证伪（别再试）

1. 在线 ReID（GTA/recovery 激进恢复）：跳号+幽灵框，已关（见 07-19 研究笔记）
2. 离线外观关联（A3 OSNet）：与 motion-only 零差异
3. SAM2 掩码抠图再提特征：AUC 0.947→0.901，更差（球衣颜色号码被抹掉）
   结论：**generic 外观路线死了；要提升只能靠篮球专用训练数据重训（卡在许可证
   internal-evaluation-only）或号码锚定。**

## 用户拍板的架构方向（"类人认知"五层）

1. 碎轨迹（连续，安全底座，已有）
2. 线索采集：队色（已有）、court/速度（已有）、身高体型（box）、**号码（在建）**
3. 延迟决策：证据不足的轨迹段标"未决"，不硬接
4. 全局指派：整场轨迹段当约束题解（同队同色、号码唯一、时间不重叠）
   ——对接旧任务卡 `07-10-offline-global-association`
5. 回溯：后读准号码，回头给"未决"段正名

## 号码实验当前状态（新会话从这里接）

**【2026-07-21 更新】号码锚定已收口，全场成片已交付。** 详见
`.trellis/tasks/07-15-reid-production-validation/research/2026-07-21-number-anchor-overnight-deliverable.md`。
要点：82 轨迹→69 身份（11 个带队+号标签，5 对号码合并）；GT FP=0、接续 4→5；约束校验 0 违规；
成片+9 速览在 `~/basketball-review/number-anchor-cba-test1/` 与 bb198 产物库。
VLM 通道：Antigravity 8045 用 `/v1/chat/completions`（v1beta 坏），第二读者 GLM glm-4v-flash
（key 在本机 9router 归档库）。待用户：复核 GT 0:49、决定是否 commit（工作区 6 新 2 改）。

<details><summary>历史状态（2026-07-20 晚，已被上条取代）</summary>

1. ✅ 已提取：`bb198:/home/d0ng/basketball-artifacts/reid-production-r9/e4faaf7/jersey-crops/cba-test1/`
   82 段轨迹、212 张球衣 crop（top-3 score 帧，胸背区域 3x 放大）+ `jersey-crops.jsonl` manifest。
   肉眼抽查可读（#22、#1 等清晰）。
   脚本 `extract_jersey_crops.py`（待入库）。
2. ⏳ 待跑：VLM 读号码。脚本 `read_jersey_numbers.py`（待入库）——逐张问号（0-99 或 -1），
   轨迹内多帧多数投票。**通道未定**：
   - Antigravity 代理（bb3 的 127.0.0.1:8045，4 月后没跑过，gemini-3-flash 走这里）
   - 9router（MacBook-Pro-5 的 127.0.0.1:20129，在跑但上游不通）
   - 本地 Qwen2-VL-7B-AWQ（bb198 8G 可装，免费但慢）
   用户到 bb3 后大概率能直接启动 Antigravity 代理。
3. 评估方式（纪律）：号码合并决策只在 110 盲审 GT 上打分——
   同队+同号→same；同队+异号→different；任一未决→abstain。
   接续率必须大涨、错接必须仍为 0，否则承认失败。
4. 后续：号码锚定有效 → 接 `07-10-offline-global-association` 做全局指派 →
   出新成片（ID 显示为"红队23号"）。

</details>

## 操作纪律（用户要求）

- 结果用数字说话；不许把 proxy 指标当身份指标；人工 GT 冻结前不开 HOTA/IDF1/IDsw。
- 生产默认永远 motion-only，直到 gate 全过。
- 许可证 gate 未清（A3 训练数据 internal-evaluation-only），appearance 只作评估。
- 大批量并行活优先用子代理（用户明确要求）；注意 EasyTier 断连重试。
- 本机资产（MacBook-Pro-5）：`~/basketball-review-r9/`（两个审核包、demo 视频、项目总结.md）、
  `/tmp/r9_event_review/`（全部新脚本暂存）。

## 新会话第一句话建议

> 读 basketball-sam/SESSION_HANDOFF.md，接着做号码锚定实验：先确认 VLM 通道
> （Antigravity 代理 8045 是否已启动），然后跑 212 张球衣 crop 的号码识别，
> 多帧投票后在 110 条盲审 GT 上打分给我看。
