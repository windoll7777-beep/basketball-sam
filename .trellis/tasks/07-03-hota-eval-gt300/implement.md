# Phase A Implementation — HOTA Baseline Closure

## Objective

用现有 3 个短片段完成可信 GT 和当前 OccluBoost baseline。此任务只建立评测事实，不换 tracker、不改检测模型。

## Inputs

- `runs/cba2_occ_rec2/tracks.jsonl`
- `input_video/cba_test1.mov`
- `courtstate/experiments/hota_eval/clip{1,2,3}_tracks_window.json`
- `courtstate/experiments/hota_eval/clip{1,2,3}_clip_clean.mp4`
- `courtstate/experiments/hota_eval/annot_helper.py`
- `courtstate/experiments/hota_eval/tracks_to_mot.py`
- `courtstate/experiments/hota_eval/run_eval.py`

如果视频或 tracks 仅存在于 198，先记录真实路径和 checksum，再拉到 `/tmp`；不要复制进 Git。

## Steps

1. 读取任务 PRD、journal 中 2026-07-06 的 HOTA 交接和 experiments spec。
2. 运行 `ANNOT_SELFTEST=1 python3 courtstate/experiments/hota_eval/annot_helper.py`。
3. 核对 3 个 clip 的帧范围、视频起始帧、tracks 数量和是否包含 team 信息。
4. 用 `web_annotate.html` 修正 bbox 与持续 ID。代理可生成预标注，但最终身份连续性必须由人类抽检。
5. GT 存放到 `/tmp/cba_tracking_cycle/gt/v1/`；生成 manifest，包含 clip、原视频帧范围、校对者、日期、checksum。
6. 用 predictions 复制为 fake GT 跑 TrackEval：HOTA/DetA/AssA/IDF1 应接近 1，IDsw=0。失败先修评测器，不跑真实排名。
7. 扩展或封装 `run_eval.py` 以支持三个独立序列和 combined 结果；保持单序列向后兼容。
8. 对当前 `cba2_occ_rec2` 输出跑真实 GT，保存逐 clip 与 combined JSON。
9. 对最低分片段抽取至少 10 个失败事件，按父任务 error taxonomy 分类。
10. 写轻量报告 `docs/research/2026-07-10-hota-baseline.md`，只提交指标、manifest 摘要和结论，不提交 GT/视频。

## Validation

- `annot_helper.py` self-check 通过。
- `tracks_to_mot.py` 坐标抽样与源 bbox 一致，frame 为 1-indexed。
- fake-GT 满分 sanity 通过。
- 真实指标重复运行结果一致。
- `git diff --check` 通过；新增脚本有类型注解和 `main() -> int`。

## Gate

只有以下条件同时满足才完成：

- 三个 clip 均有人工抽检的 GT manifest。
- baseline 有逐 clip + combined 指标。
- 至少 10 个失败事件已分类。
- 明确记录当前 baseline commit、输入 checksum 和运行环境。

## Stop / Escalate

- 无法判断球员真实身份：标 `needs_human`，不得猜测。
- GT 对齐帧号不明：停止评测，先解决 frame mapping。
- fake-GT 不满分：停止真实评测。

