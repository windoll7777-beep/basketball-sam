# Phase 0 baseline freeze

Date: 2026-07-26

## 状态

Phase 0 已启动，代码和历史结果已收敛到新总任务。正式生产回退点仍为
**motion-only A**；号码锚点是已验证的辅助身份信号，不替代 tracker baseline；
box-level GT 工具可用，但尚无人工完成的 `corrections.jsonl` 或最终 TrackEval GT。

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

## 验证

- 新增 pytest：5 passed；
- box-GT `--selftest`：add/modify/delete/relabel + duplicate gid 精确命中通过；
- 合成 package build、JSON marker 替换、注入后 JavaScript 语法、MOT GT 行数通过；
- 原有关联测试 20 项、shot contract 5 项、runtime 11 项和 blind-review
  deterministic suite 全通过；
- `git diff --check`、JSON parse、Python compile、`bash -n` 通过。

## 下一 Gate

在不调用 GPU 的前提下，从 `cba-test1` 选择第一个 100–150 帧连续高风险窗口，
复用冻结 detections/tracklets 生成 package。人工审阅后得到第一份真实
`corrections.jsonl`，完成 replay → MOT GT → round-trip。该 Gate 通过前不训练模型。
