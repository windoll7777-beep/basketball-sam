# Window 5 盲选、冻结检测与整轨复核

## 完成态

Window 5 已在任何本窗口 detector 输出或人工 Gold 打开前冻结为 **f619–739**，共 121
帧。它与 f740–860 的 Window 4 不重叠，且没有回到旧窗口调阈值。

## 盲选合同

- 输入 normalized tracklets SHA256：
  `5fbb6ac742ab2250437b293d5aa32e98965156245ce2254ec056006197db53ec`；
- candidate range：f551–912；排除：f740–860；窗口长度：121；
- 选择字段仅为 frame、raw-track key、bbox geometry、observed team；
- `labels_used=false`、`review_opened=false`、`detector_outputs_opened=false`；
- 选择报告 SHA256：
  `49c73a22aeaf7d7eeac1102d1170c6fa08b971575cfa7dc4dd97824238c25b77`；
- 独立重复运行逐字节一致。

冻结窗口统计：1,111 个 observation、17 条 raw track、155 个同队接触 pair event、179
个高重叠 pair event、27 个 gap event、13 个 start/end churn event。

## 原帧冻结

原视频只读来自 bb198：
`/home/d0ng/basketball-sam/input_video/cba_test1.mov`。本地落盘后 SHA256 为：
`61f09f8b205dd24accf3c7d4c07634099483235c1cc9fc4b36b7acad493cb6d1`，与既有冻结清单
一致。为保护 bb198 CPU，远端没有解码；121 帧全部在本机使用项目既有 OpenCV JPEG
quality 95 流程生成，目录 SHA256：
`8c82ac8f0e61a9aefcf5592f2de87935fc9ed17f5be1439ff6c2c0e869b681f0`。

## 冻结 detector prediction

参数与 Window 2/4 相同，未针对 Window 5 调整。

- gap v1：27 个 gap event、0 个 boundary candidate、0 appearance unavailable；报告
  SHA256 `787c9710ed244a108d9d1b726cd11622321ca9d6f085fa8f8affcb5782577000`；
- continuous v1：17 条 raw track、839 个可评估连续切点、38 个阈值前 raw candidate、
  8 个邻域抑制后 candidate、0 appearance unavailable、0 missing frame；报告 SHA256
  `5ad28d4113168987e660b0b5e4984fde030fb9fe9b2b8502a5af1096d0fffabe`；
- 两类 detector 各自独立运行两次，报告逐字节一致。

以上只是无答案 prediction，不能称 TP/FP、precision 或 recall。

## Whole-track Gold 包

人工包位置：

```text
gold0-cba-test1-w5-f619-739/track-integrity-review-v1/
```

- raw tracks in window：17；至少 2 个观察的 review cases：16；
- 1 条单帧短轨排除并保持 unknown；
- binding SHA256：
  `b40e4427cf94d760e81519ef2edd3b5236eaebef7299a3a1291d4cd24d7bec47`；
- manifest SHA256：
  `2a499b20e78e961eb2be223adca064d18db866086648a2d699d2c0a408f99c07`；
- 主包与独立重复包整目录逐字节一致；
- 公开 JSON 只有 `review_id/review_order/evidence/order/path/gap_before`，不含 raw
  track/frame、team、score、candidate 或 detector 字段；
- 页面默认 1 帧/秒，提供暂停、逐帧与拖动。

## Owner 回收与 detector 覆盖

owner 导出：

- 文件 SHA256：
  `383692d6a5926a2c86d054333b1ae5bda9f13d3a0e98c6b9d4799da6afe2f1b8`；
- 16/16 题、review order 1–16、binding 全部校验通过；
- 14 `pure_track`、0 `impure_track`、2 `uncertain`；
- 正式 integrity audit SHA256：
  `2bfd12de20b2256a454ba9cb824268c2f39d7ce444a5373de25104f571dfe889`；
- 主导入与独立重复导入整目录逐字节一致。

两条 uncertain 分别为 46 observations / 1 gap 与 19 observations / 4 gaps。视觉抽查显示：
第一条在断帧前后存在相似白衣目标，现有框无法唯一证明连接；第二条多次由同一绿框同时
覆盖前景黑衣与后方白衣。两者都不重复逼审、不生成推断性 owner quality note，继续
保持 unknown。

新的整轨/候选覆盖审计验证了同一冻结 tracklets 与完整 checksum 链：

- 8 个 continuous candidate；
- 7 个落在 `pure_track`，记为 provisional false positive；
- 1 个落在 `uncertain`，排除；
- 0 candidate 落在 impure track，因为本窗没有 owner-observed impure track；
- `candidate_precision=null`、`detector_boundary_recall=null`；
- coverage report SHA256：
  `4abffabb9436d22b62609bbeabb06fe05d51095a38cd3abfae35004be272dcbe`；
- coverage manifest SHA256：
  `6a19421b412580d360b3857ccd9b42d2878e079acdb5ff8a59f18134c75b67db`；
- 独立双跑整目录逐字节一致。

Window 5 不改 detector 阈值、不进入生产或训练。下一步应转向不同比赛/转播条件的 held-out
窗口，而不是继续消耗同一场剩余低信息帧。
