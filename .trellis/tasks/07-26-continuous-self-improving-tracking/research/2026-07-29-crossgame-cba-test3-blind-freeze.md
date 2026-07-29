# 跨比赛 CBA3 盲选、冻结检测与整轨复核包

## 评估边界

下一窗使用 `cba_test3.mp4` 的 f323–443，共 121 帧。它是不同于
`cba_test1.mov` 的 CBA 比赛/转播素材，约 24.98 fps，可直接复用 Window 4/5 按帧冻结的
detector 参数。该视频历史上参与过 tracker/ReID 开发，因此这里的 blind 只表示：当前
track-atom detector 参数已冻结，且本窗口选择没有读取 boundary/integrity review 或本窗
detector 输出；不得宣称它是全项目从未见过的素材。

50 fps 的 `testing.mp4` 暂不直接套用同一按帧参数。否则 context、guard 与 separation 的
实际时间都会缩短一半；它留到 fps-aware 时间合同明确后再做跨转播域验证。

## 冻结输入

- 视频：`cba_test3.mp4`，SHA256
  `820e4935c77a8031f4bc4e2ea5c2efefe843d0a634cc73234c14f75b0fd90671`；
- team tracklets：12,266 行，SHA256
  `6562a0406de502a6747f5e8a23131ee475efb008b0f5d15da9e25116c25be126`；
- live shots：f25–488、f905–1410、f1608–2101；non-live 区间在窗口选择时显式排除；
- 视频和既有 tracklets 只读传回本机，远端未解码、未运行 CPU 重任务；
- bb198 查询时 RTX 3060 Ti 为 15/8192 MiB、0% utilization，EasyTier 未改动。

## 盲选结果

选择只读取 observation geometry、observed team、gap 与 track churn；
`labels_used=false`、`review_opened=false`、`detector_outputs_opened=false`。使用与 Window 5
相同的 121 帧窗口、stride 1、contact/high-IOA 参数，从三段 live shot 中选出 f323–443：

- 1,090 observations、23 raw tracks；
- 342 same-team contact pair events；
- 370 high-overlap pair events；
- 31 gap events、21 churn events；
- 选择报告 SHA256：
  `bfae46522ec730099899f06d50e8b3ced7a1cb13674bbefdcdcb61c4f467a69b`；
- 独立重复选择逐字节一致。

## 冻结 prediction

本机 OpenCV quality 95 解码 f323–443；使用 Window 4/5 冻结参数：

- gap detector：31 events、2 boundary candidates、0 appearance unavailable；报告 SHA256
  `54ddbafec5420eb67717af3357a9a02c18b932f54de3211d05d2009835bb7348`；
- continuous detector：758 contiguous splits、0 raw/suppressed candidate、0 missing frame；
  报告 SHA256
  `3883c2e63b36a9376baaa84f81ce1a000979b180003dded9e93b5056f4432a9b`；
- 两类 detector 的主跑与独立重复跑均逐字节一致。

以上仍是无答案 prediction，不能报告 TP/FP、precision 或 recall，也不能据此调阈值。

## Whole-track 匿名普查包

全量普查覆盖 23 条 raw track 中全部 21 条至少 2 个 observation 的轨迹；2 条单帧轨迹
排除并保持 unknown。包内有 1,088 张按时序证据图，公开页 leak scan 不含
track/frame/team/score/candidate/detector 字段。

- binding SHA256：
  `82bc788a9649344ee484f59d775929168c214977cc5ccfc9a342f02e7d328a9f`；
- manifest SHA256：
  `9da5b3b95aa70e315105f7169aa66d2d08156ca9edc7d44c53e38fa8161153c6`；
- evidence tree SHA256：
  `80660b77bb76dbd2e34b90198a541585edd5b98cd9823b699b10358523d95838`；
- 主包与顺序生成的重复包整目录逐字节一致。

第一次并发构建时本机数据盘只剩约 121 MiB，两个不完整包写满磁盘并使 OpenCV
`imwrite` 失败。仅删除这两个无 manifest 的可重建半成品后，空间恢复到约 19 GiB；视频、
tracklets、冻结选择和 detector 报告均未受损。随后改为顺序构建并通过完整性核验。

当前停在 owner whole-track 复核之前。导出未回收前不打开指标；如果存在 impure track，
再独立定位精确边界；uncertain 始终保留 unknown。
