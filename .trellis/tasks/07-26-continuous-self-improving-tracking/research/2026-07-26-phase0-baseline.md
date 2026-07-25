# Phase 0 baseline freeze

Date: 2026-07-26

## 状态

Phase 0 已启动，代码和历史结果已收敛到新总任务。正式生产回退点仍为
**motion-only A**；号码锚点是已验证的辅助身份信号，不替代 tracker baseline；
box-level GT 工具可用，第一个 121 帧密集窗口已打包并通过无修正 replay；但当前
`frames_reviewed=0`，尚无人工完成的 `corrections.jsonl` 或最终 TrackEval GT。

机器可读冻结文件：`../baseline_manifest.json`。

## 本轮完成

1. 未提交号码锚点、身份构建、约束、打分、视频渲染和 box-GT 工具已审查；
2. correction 从 gid 级升级为 `box_key` 级，能精确处理同帧重复 gid；
3. VLM 号码只接受严格纯数字响应，跨读者并列冲突保持 undecided；
4. 约束检查发现违规时返回非零，并新增身份跨队冲突检查；
5. 既有号码数据复验仍为 0 项约束违规；
6. 旧任务完成 keep/absorb/stop/defer/superseded 分流；
7. bb198 GPU blocker 被定位为 535 内核模块与 580 NVML 库不匹配。

## 提交

- `3c56af9` — number anchors + box-level GT replay + tests/spec；
- `871e197` — Feishu optional resolve/argument safety；
- `32af9aa` — continuous tracking and self-training roadmap activated。
- `8c543f2` — checksum-bound dense review window preparation。

## 验证

- 新增 pytest：5 passed；
- box-GT `--selftest`：add/modify/delete/relabel + duplicate gid 精确命中通过；
- 合成 package build、JSON marker 替换、注入后 JavaScript 语法、MOT GT 行数通过；
- 原有关联测试 20 项、shot contract 5 项、runtime 11 项和 blind-review
  deterministic suite 全通过；
- `git diff --check`、JSON parse、Python compile、`bash -n` 通过。
- 真实 `cba-test1` f300–420：121 帧、1241 个预填框、17 个预填身份、1751 个
  detection candidates，0 个空预填帧；
- 新版 replay 保持原 v0 MOT GT 字节不变（1241 行，SHA-256 `0b4c736a...`），
  同时输出 1241 行 `reviewed_boxes.jsonl` 和审核覆盖摘要；
- 摘要为 0/121 已审核，证明系统不会把未人工确认的 prefill 当作 Gold GT。
- 第一轮视觉抽查证明逐帧 team 分类会在 4 条轨迹上抖动；prepare 已改为 identity
  team 稳定默认并保留 `observed_team`，重建后 stable team 翻转为 0，MOT GT 仍
  与原 v0 字节一致。

## 下一 Gate

本机已打开 `cba-test1` f300–420 审核包。下一 Gate 是人工逐帧确认 121 帧，导出
包含 `attrs` 和 `frame_status` 的第一份真实 `corrections.jsonl`，再完成
replay → MOT GT/reviewed boxes → round-trip。该 Gate 通过前不训练模型。
