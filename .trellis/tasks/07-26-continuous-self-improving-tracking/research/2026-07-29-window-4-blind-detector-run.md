# Window 4 冻结 detector 盲跑

## 输入冻结

- 指标窗口：cba-test1 f740–860，共 121 帧；
- normalized tracklets SHA256：
  `5fbb6ac742ab2250437b293d5aa32e98965156245ce2254ec056006197db53ec`；
- 原视频 SHA256：
  `61f09f8b205dd24accf3c7d4c07634099483235c1cc9fc4b36b7acad493cb6d1`；
- detector 帧由项目既有 OpenCV 流程以 JPEG quality 95 生成，目录 SHA256：
  `8983bdca82603d7fa53c4bc5397f56c455e53fd03f2eadb401d2626cd6ea35e7`；
- 代码基线：`5369810`；
- detector 参数与 window 2 冻结值一致，未针对 window 4 调整。

先前在 bb198 用 ffmpeg q=2 生成的 121 张临时帧未用于 detector，因为它与冻结
OpenCV q95 预处理不同。本地 rsync 曾一度只显示 56 张，残缺目录也未用于计算。

## 无答案预测

gap v1：

- 38 个 raw-track gap event；
- 3 个 boundary candidate；
- 0 个 appearance unavailable；
- 报告 SHA256：
  `29be6cb69568cee85059baf4c83073cae7e80d6d537f5a05b9150ca0f2cba265`。

continuous v1：

- 23 条 raw tracks、838 个可评估连续 split；
- 45 个阈值前 raw candidate，经 8 帧邻域抑制后 10 个 candidate；
- 0 个 appearance unavailable、0 张缺图；
- 报告 SHA256：
  `eb39fd024c62a9a2b79274b92945da8da6f88cb1715956d24a7b404714ba02ce`。

两个 detector 分别独立运行两次，报告逐字节一致。此时没有读取 Window 4 人工身份
答案，因此以上只能称 prediction 数量，不能称 TP、FP、precision 或 recall。

## 人工复核包

13 个候选已合并为 candidate-only 三按钮匿名包：

- 每侧最多 4 张连续 crop，只回答 `same_identity`、`different_identity`、`uncertain`；
- 页面不含 raw track ID、frame ID、detector 类别、score 或预测理由；
- 指标窗口仍为 f740–860；人工证据额外需要 f861 一张 post-window halo，单独放在
  review frame 目录，不改变 detector 帧目录及其 checksum；
- 122 张 review frame 目录 SHA256：
  `d0804b27f3d33c4caa9b8a6797721083a98b90391fe72690b1e0bfea871eab22`；
- 13 题实际需要的 73 张证据帧指纹：
  `05de6d9053c710587f113df1cb0924d05798b2f52e4aad25852431e3ba973e92`；
- binding：
  `d6148bb3dbb730845918fba77a445fc162922f9d43b14ac5f41aaa8fc8e8c86b`；
- manifest SHA256：
  `d245273f5572c71328b61650d804d0ce02e90d502ffd40107b9c8f0329601ba0`；
- 两次独立构建整目录逐字节一致，公开页面 leak scan 为空。

人工导出与 binding 校验完成前，不打开 held-out 指标，不回调阈值，也不启动自训练。
