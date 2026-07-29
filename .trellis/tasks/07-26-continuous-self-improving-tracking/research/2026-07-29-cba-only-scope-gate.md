# CBA-only 素材范围 Gate

## 用户范围

本项目只处理 CBA 比赛。素材是否可解码、是否已有 tracklet、是否适合跨域测试，都不能
替代赛事来源校验；非 CBA 视频不得进入审核、训练、最终测试或项目进度统计。

## 本次纠正

`testing.mp4` 经用户视觉确认不是 CBA。本轮已立即停止其 6 题 candidate review，未回收
任何人工标签、未启动训练、未改变生产设置。活动 artifact 目录已从 Codex visualization
移出，完整隔离到：

```text
/private/tmp/rejected-noncba-testing-fiba-20260729
```

目录约 53 MiB，可恢复但不再作为项目输入。先前提交中的 testing-FIBA 研究记录已删除，
执行计划不再把该素材计为进展。

## 可复用与不可复用

- 保留：FPS 等时缩放、nonlive 排除、输入 checksum、物化帧逐张校验、detector bundle
  失败关闭。这些是 CBA 素材也需要的通用安全能力。
- 拒绝：testing-FIBA 的选窗、候选数、审核页面和任何基于它的效果结论。
- 新 Gate：`freeze_fps_aware_track_atom_audit.py` 必须显式接收 `--competition CBA`；selection
  写入 `competition=CBA`，后续 bundle validator 再次校验。非 CBA 在首个入口和最终 bundle
  两处都必须失败。

## 后续 CBA 路径

只从 `cba_test1` 与 `cba_test3` 的 checksum-bound 资产继续。现有 CBA3 已完成完整性普查、
混轨定位和保守 component 重放；下一步应补充新的 CBA 比赛素材作为真正未暴露测试，或在
现有 CBA 资产内做不冒充 unseen 的开发审计。没有第三场 CBA 时，不用非 CBA 视频凑测试集。
