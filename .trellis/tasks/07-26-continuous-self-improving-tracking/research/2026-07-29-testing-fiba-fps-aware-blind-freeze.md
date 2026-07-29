# Testing-FIBA 50 FPS 跨域盲审冻结

## 结论

`testing.mp4` 可作为参数冻结的跨域诊断，但不是最终 unseen test：历史 R9 已经对它生成过
prediction 和 90 条选择项，虽然这些项目没有被 reviewer 打开或赋予人工身份标签。因此
exposure 固定为 `unreviewed_predictions_only`、`final_test_eligible=false`。本轮没有打开
身份标签、没有调 detector threshold、没有启动训练或生产改动。

## 输入与资源边界

- video：698 帧、848x478、50 FPS、13.96 秒，SHA256
  `4a9a287b5b5e99c0d94a52b25a647f4e59b35f4acd18fe1beed5aad968e0f06e`。
- shots：live f0-465、nonlive f466-547、live f548-697，SHA256
  `c96e48f4ae02b2a1fef96c5bff03329557ff871da6dae7ad3da824a3b5c52d2f`。
- normalized tracklets SHA256
  `69dfb4378cb6d674ffa0b448c54ca57113e995925eeb3455f25cea3d235b17b7`。
- 视频和预测账本从 bb198 只读取回；解码、检测和审核包生成均在 Mac 本机低负载完成。
  未使用 bb198 CPU/GPU，未重启或修改 EasyTier。

## FPS 时间合同

参考 FPS 为 `25.019607843137255`，目标 FPS 为 50。frame span 按真实时间 half-up，sample
count 按 `N-1` 间隔缩放再加 1：

| 项目 | 参考 | 50 FPS |
|---|---:|---:|
| selection window | 121 | 241 |
| gap context | 3 | 5 |
| gap min missing | 1 | 2 |
| gap saturation | 10 | 20 |
| continuous context | 4 | 7 |
| continuous guard | 2 | 4 |
| continuous min context | 3 | 5 |
| continuous separation | 8 | 16 |

score threshold 0.55 与 appearance threshold 0.38 保持冻结，未按帧率改动。

## 冻结选择与物化

- label-blind 选择 f0-240，共 241 帧、2153 observations、29 raw tracks；同队接触 pair
  434，高 overlap pair 506，geometry gap 92，track churn 46。
- selection SHA256
  `02537c153e6182c7cf9d19f9d603fde52cbe879dcb2dd7f1f07bd4b652af19ef`；frame samples
  SHA256 `6ca4cc6bddf7064a236b62b19b443c7c88dd71fe5cea49fb858849bc26710abf`。
- OpenCV absolute seek、JPEG quality 95、CPU threads 2 物化 241/241 帧。manifest SHA256
  `7b69c85f7768706e0f368340340d58f999112d8a217667b2e6f481a4c9b5ea61`，规范输出重复运行
  逐字节一致。

## 冻结 detector 结果

- gap：74 个 gap event、3 个 candidate、0 appearance unavailable；SHA256
  `a7b52b1903bd75cefe640b837ebe9e8dfecf2fbb147c30e43a96bab55749c977`。
- continuous：1257 个可评连续切分、9 个 raw candidate、抑制后 3 个 candidate、0 缺图、
  0 appearance unavailable；SHA256
  `7df6dbc34f10d735f8c9fa52a7ed3d1f61a0012b63a6a4df83ff6a0b11734339`。
- 两个 detector 都独立复跑且逐字节一致。候选只是基于球衣颜色等弱证据的 advisory
  change point，不自动切轨，也不产生身份。

新增 bundle validator 对 241 张 JPEG 逐张重算 checksum，并验证 selection/materialization、
tracklet checksum、frames dir、frame range、FPS 目标参数与冻结阈值。正式 bundle audit
通过全部检查，SHA256
`cd2dc3c9ef3d12a049c88750a85446bdea152601c2ece2e798ce13114b0e37ca`，复跑一致。

## 最小人工范围与停止线

candidate-only 盲审包只有 6 题，每边 7 张静态放大图，binding
`3d868ddcda23baa3d01f7b732e74a1cc75453b3fdfcb2d293e19168de0f962ac`，manifest SHA256
`a9d3cf144ab8a4b825867d5b1cd9214b6067f61845c44d53ffd2f61067c7c167`。公开页不含 raw
track/frame、detector score 或旧 prediction，按钮仅为 same/different/uncertain。

这 6 题只验证 candidate precision；没有审 non-candidate，boundary recall 必须为 null。
结果回收前不启动 whole-track 普查；若候选精度仍明显不足，停止继续扩大人工标注，先修正
detector/框证据。即使精度尚可，进入训练前仍需独立 whole-track 完整性覆盖和双审 Gold，
不能把 candidate-only 结果当作可训练身份样本。
