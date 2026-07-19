# Implementation Plan

## Review gate

- [ ] 用户确认本 PRD、design 和执行顺序。
- [ ] 确认当前 R8 任务已收口，再将本任务 `task.py start`；review 前不生成
  R9 数据或打开 held-out 指标。

## 1. 冻结输入与切分

- [x] 在 198 上只读核验三份视频的 SHA-256、ffprobe 元数据和边界解码帧
  SHA-256。
- [x] 审核 `cba_test1.mov`、`testing.mp4` 的 shot/cut/live，选择每场至少
  300 个 live frames；不得读取身份 GT 来选片。
- [x] 生成 `dataset-manifest.json`，显式标记 Game A regression、Game B/C
  held-out、frame mapping、fps、尺寸和总 live-frame 数。
- [x] 若三场不足 1,000 个可评测 live frames，停止并回到 planning，不缩小
  验收口径。

## 2. 100 帧 smoke

- [x] 固定 Git commit、环境、checkpoint checksum 和所有 A/B 参数。
- [x] 用 100 帧 smoke 验证 detection -> shot -> tracklet -> quality gate ->
  prototype -> association -> execution-contract metrics -> overlay 全链路；身份准确率
  metrics 不在人工 GT 冻结前伪造。
- [x] 验证 50 fps 时间换算、source/clip frame mapping、cut reset、缺 appearance
  回退 A 和跨队硬拒绝。
- [x] 同输入重跑一次，关键 JSONL 和执行合同指标必须 byte-identical；身份准确率
  指标等待人工 GT 冻结后再打开。

## 3. 生成预测与审核材料

- [x] 复用历史 500 帧的 checksum-matched detections/tracklets；任何 checksum
  不一致都重新生成，绝不混用。
- [x] Game B/C 顺序生成相同 detector/tracker 输入，A/B 共享不可变 boxes 和
  tracklets。
- [x] 生成候选 edge evidence、accepted/uncertain/rejected 队列和盲审页面；
  页面不显示 A/B 决策。
- [x] 保存 before/after overlay 和高风险事件短视频。

## 4. 冻结人工 GT

- [ ] 人工校正 tracking GT，记录 reviewer、版本、修正统计和 checksum。
- [ ] 按固定 seed/strata 审核至少 100 个接续候选和 100 个拒绝候选，标记
  same/different/uncertain 与每项耗时。
- [ ] 校验同一人不跨 shot/game 延续、无重复 frame/object、boxes 合法且
  source-frame 对齐。
- [ ] GT 冻结后只允许带版本号的勘误；不得静默覆盖。

## 5. 打开 held-out A/B

- [x] 先跑完整历史 500 帧 regression，再按 Game B、Game C 顺序跑 held-out。
- [x] 修复 per-shot runner 只声明 `TS_REID`、却未向 tracker 传播
  `TRACK_REID` 的执行合同；用日志证明 motion A 为 `with_reid=False`、online
  ReID B 为 `with_reid=True`。
- [x] 在历史 500 帧冻结 detections 上做 online ReID A/B，并用只作诊断的
  overlap-churn proxy 定位“碎片减少但重叠跳号增加”的退化。
- [x] 拆分 primary association、IoU recovery、second pass 和 pure-appearance GTA
  的保守消融；在 identity GT 冻结前不把 proxy 改善写成 IDSW 改善。
- [x] 若消融仍显示 prototype 污染，验证 overlap-aware feature freeze 与分离后
  恢复；未同时降低碎片和跳变 proxy 前保持 online ReID 关闭。
- [ ] 从 overlap/jump 事件生成遮挡前后干净 crop 与匿名人工身份 GT；用同队
  hard negative、球衣区域和轨迹连续性训练/评估类别敏感特征，不再调 generic
  OSNet 的全局阈值。
- [ ] 每场独立算 HOTA、AssA、IDF1、IDsw、pair 指标、false/missed merge、
  coverage 和 QA 成本；combined 只作 diagnostic。
- [ ] 与冻结 A 比较父任务 gate，并逐项核查跨队冲突、recall、失败事件。
- [x] 完整 A/B 再运行两次，形成三次确定性证据；不一致则停止判定并定位。

## 6. 成本、许可证与结论

- [ ] 汇总 wall/GPU time、VRAM、磁盘、重试、恢复点、人工分钟和 QA 秒/项。
- [ ] 分别确认仓库代码、A3 checkpoint、ImageNet 初始化权重和训练数据
  许可证；任何 unresolved 项都阻止 `Go`。
- [ ] 输出 per-game 表、macro 表、错误 taxonomy、before/after 页面和唯一主因。
- [ ] 给出 `Go / Conditional Go / No-Go`；未过 gate 时保持生产默认 A。

## 7. 交付与收口

- [ ] 将同一 checksum 的结果包同步到本机交付目录；验证视频可播放、链接和
  manifest 可复现。
- [ ] 有可用连接器和明确外部写入授权时再交付 Hermes 飞书，否则记录 blocked。
- [ ] 更新研究报告、Trellis journal/spec（如产生可复用规则）、提交所有 Git
  变更；不把大视频、weights、crops 或 embeddings 加入 Git。

## Rollback points

- 数据冻结失败：保留只读审计结果，不生成预测。
- smoke 失败：保留日志和 stage manifest，不进入 500/held-out。
- GT 或对齐失败：废弃该版本号，旧 GT/预测不覆盖。
- 指标或许可证失败：记录 No-Go/Conditional Go，关闭 appearance opt-in，
  生产继续使用 A。
