# R9：500 帧与跨比赛生产验收

## Goal

验证篮球部位 ReID 链路是否在长片段和跨比赛条件下真实改善身份稳定性，并完成交付与许可证判断。

## Requirements

- 冻结 3 场独立比赛：历史 500 帧回归输入、`cba_test1.mov` 和
  `testing.mp4`；视频、帧范围、fps、帧数和校验和写入 manifest。
- 历史 500 帧输入按自身校验和作为权威输入，不在缺少逐帧证明时声称
  它是当前 `cba_test3.mp4` 的直接裁剪。
- 顺序运行 100 帧 smoke、完整历史 500 帧、至少一个连续 400 帧以上的
  live shot，以及另外两场比赛各至少 300 帧人工可评测 live frames；总计
  至少 1,000 个可评测 live frames。
- R8/R8.1 已使用过的比赛只作回归；`cba_test1.mov` 和 `testing.mp4` 作
  held-out，打开 held-out GT 指标后不得调参。
- 身份只在同一 live shot 内连续，cut 处重置；不要求跨比赛或跨 shot
  维持同一个人物 ID。
- 固定报告 HOTA、AssA、IDF1、IDsw、pair F1、false merge、missed merge 和 QA 秒/项。
- HOTA/AssA/IDF1/IDsw 按 clip 和 game 报告；跨 clip ID 重置后的 combined
  数值只能诊断，不能决定 promotion。
- 记录 GPU 时间、显存、磁盘、失败恢复和人工成本。
- 生成 before/after overlay、关键错误接续页和 go/no-go。
- 检查代码、权重、训练数据许可证三层状态。

## Acceptance Criteria

- [ ] 500 帧和跨比赛验证均可复现。
- [ ] held-out 两场的预声明 per-game macro 达到父任务 promotion gate；每场
  pair precision 不下降、false merge 不增加，且无跨队硬冲突。
- [ ] 至少人工检查 100 个候选接续事件和 100 个候选拒绝事件；每项保留
  same/different/uncertain、证据帧、reviewer 和审核耗时。
- [ ] GT 不读取候选 A/B 的最终身份决定；参数与阈值在打开 held-out 指标前冻结。
- [ ] 最终视频、指标、错误集和运行说明交付到本机与 Hermes 飞书。
- [ ] 输出 `Go / Conditional Go / No-Go` 和下一步唯一主因。

## Non-Goals

- 不把单场过拟合结果称为生产成功。
- 不把历史 tracker 预填框或算法聚类直接当人工身份 GT。
- 不在 R9 顺带完成整场比赛断点 Pilot；该范围由 E2 任务负责。
