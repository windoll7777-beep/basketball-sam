# 体育身份追踪外部方法复核（2026-08-06）

## 结论

公开研究支持本项目保留“在线短轨 + 离线身份整理”，但不支持把号码票数、通用 ReID
或球衣颜色单独当作身份真值。下一步应先做候选 bakeoff，而不是直接实现一套新阈值。

## 1. Global Tracklet Association（GTA）

- 论文：https://openaccess.thecvf.com/content/ACCV2024W/MLCSA2024/papers/Sun_GTA_Global_Tracklet_Association_for_Multi-Object_Tracking_in_Sports_ACCVW_2024_paper.pdf
- 官方代码：https://github.com/sjc042/gta-link
- 把错误分为 mix-up（单轨多人）和 cut-off（同人碎轨），使用 Splitter 后接 Connector。
- 对 SportsMOT/ SoccerNet 多种基础 tracker 都提高 HOTA/AssA/IDF1，证明离线 split-then-link
  是值得本地验证的候选。
- 风险：官方 splitter 依赖 SportsMOT OSNet box embedding + DBSCAN；connector 使用外观均值和
  空间约束。仓库已有跨域 ReID 失败证据，因此公开成绩不能直接外推到 CBA。
- 决策：只做隔离候选基准，不复制默认 `eps/min_samples/merge_dist_thres` 进生产。

## 2. Jersey-number tracklet aggregation

- CVPRW 2024：https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Koshkina_A_General_Framework_for_Jersey_Number_Recognition_in_Sports_Video_CVPRW_2024_paper.pdf
- CVPRW 2025：https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.pdf
- 2024 工作显式使用 legibility + main-subject filtering；论文指出遮挡者可见号码会污染主角
  tracklet。这与 test11 `t2/t18` 完全同型。
- 2025 工作在轨迹聚合时过滤高不确定帧并聚合概率，而不是把每帧 argmax 当独立票。
- 决策：保留 subject-safe；把固定 bout 数降级为相关性特征，新增质量、置信度和时间/姿态分层。

## 3. Court registration before/within tracking

- FieldMOT：https://www.openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Chen_FieldMOT_A_Field-Registered_Multi-Object_Tracking_for_Sports_Videos_CVPRW_2025_paper.pdf
- 论文提出 register-then-track，利用场地坐标缓解广播镜头运动和切换。
- 风险：主要验证是合成足球和 street-view，不能视为 CBA 已证实收益。
- 决策：把可靠 court-space 作为可选 soft evidence 做本地消融；缺失/低置信坐标保持 unknown。

## 4. Broadcast identity and naive appearance risk

- GIF：https://openaccess.thecvf.com/content/WACV2026/html/Wojtulewicz_Advancing_Player_Identification_and_Tracking_with_Global_ID_Fusion_GIF_WACV_2026_paper.html
- supplement：https://openaccess.thecvf.com/content/WACV2026/supplemental/Wojtulewicz_Advancing_Player_Identification_WACV_2026_supplemental.pdf
- supplement 的 oracle 分析显示，在真实多视角广播场景中，朴素 appearance/motion 不一定提高
  association，有时还会降低；需要全局上下文。
- 决策：维持“外观不进在线 tracker、当前小数据不重训”，但允许手工 LR/公开预训练 embedding
  作为离线 soft candidate，并由 game-disjoint Gold 决定是否保留。

## 5. 对当前任务合同的修正

1. 删除首轮 `automatic coverage >= 50%` 硬门；先报告 wrong-merge=0 Pareto。
2. 7 个 `held` 是 questionable diagnostics，不是 held-out Gold；主分只用 94 clean。
3. 先做现有 detector / GTA / multi-cue 三路 splitter 候选基准。
4. 全局关联优先离线约束优化；号码负责命名，不能替代 anonymous identity linking。
5. court-space 从“身份完成后再做”调整为“可提前作为软证据，最终坐标仍后验收”。
6. test11 只作失败夹具，test10 继续封存。
