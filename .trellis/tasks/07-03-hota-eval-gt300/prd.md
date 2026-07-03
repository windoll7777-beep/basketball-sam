# HOTA/IDsw 定量评测 — 标 300 帧 GT + 评测脚本

## Goal

建一套**定量评测 pipeline**:标注 300 帧 GT 真值,把 tracks.jsonl 转 MOT 格式,用 TrackEval 算 HOTA / DetA / AssA / IDF1 / IDsw,把"id 串号"从肉眼判断变成硬指标。

**目的**: 号码方向已实锤无解(07-02 task),后续所有 tracker 改进(OC-SORT/Hybrid-SORT/BoT-SORT 等)必须有客观指标对比,不再凭"看着乱"。

## Background

- **id 互换现状**: tracker 串号严重(593 次/913帧),但一直是"肉眼判断",没法打分。
- **06-30 调研结论**: 下一步应先建 HOTA/IDsw 评测,把视觉判断变硬指标,再定哪个 tracker 真有增量。
- **数据**: tracks = `runs/cba2_occ_rec2/tracks.jsonl`(125 ids, 913 帧), 视频 = `input_video/cba_test1.mov`(1280×720, 25fps)。
- **工作流约束**: 本机写代码;198 跑任务;重活 `taskset -c 0-3 nice -n 10`;数据走 `/tmp` 不入仓;用 `bb_venv`。
- **GT 标注工时**(07-02 估算): 300 帧 ~1h(半自动预标注 + 人工修正)。

## Requirements

### Phase 1 — 格式转换 + 评测脚本(先跑通 pipeline)

- **R1.1** 写 `courtstate/experiments/hota_eval/tracks_to_mot.py`: 读 tracks.jsonl,按 obj_id 分组,转成 MOT challenge 格式(`frame, id, x, y, w, h, conf, cls, vis`,1-indexed frame),输出 `seq/tracks.txt`。cls 映射:player→1/referee→2/ball→3(或只评估 player)。
- **R1.2** 装 TrackEval(198 `bb_venv`,git clone 或 pip)。
- **R3.3** 写 `courtstate/experiments/hota_eval/run_eval.py`: 配置 TrackEval 跑 HOTA/IDF1/CLEAR,读 `tracks.txt` + `gt.txt`,输出指标 JSON。

### Phase 2 — GT 标注(300 帧 player)

- **R2.1** 写 `courtstate/experiments/hota_eval/annot_helper.py`: 半自动 —— 对 cba_test1 的前 300 帧,用现有 tracks 预填框到 CVAT 兼容格式(或 label-img XML),人工只做修正(调框 + 给正确 obj_id)。
- **R2.2** 标注范围: 仅 player 类,前 300 帧(约 12s,覆盖 1-2 个进攻回合)。
- **R2.3** 标注完成后导出 `seq/gt.txt`(MOT 格式,真值 id)。
- **R2.4** 标注规范: 同一球员跨帧用同一 id;遮挡消失重现保持 id;裁判/球不标(只评 player)。

### Phase 3 — 首次评测 + baseline 落盘

- **R3.1** 用 cba2_occ_rec2 的 tracks 跑首次评测,得 baseline HOTA/AssA/IDsw。
- **R3.2** 指标落 journal,作为后续 tracker A/B 的对照基线。

## Acceptance Criteria

- [ ] Phase 1: `tracks_to_mot.py` 转换正确(抽样比对框坐标),`run_eval.py` 在假 GT(用 tracks 当 GT 自测)下能跑通出指标。
- [ ] Phase 2: 300 帧 player GT 标注完成,`gt.txt` 落盘,规范执行(无 id 跳变错误)。
- [ ] Phase 3: baseline HOTA/AssA/IDF1/IDsw 落 journal,作为后续对照。
- [ ] 所有脚本符合 experiments spec(env 驱动、`main()->int`、类型注解、状态行 `flush=True`)。

## Constraints / Non-Goals

- **不评 referee/ball**: 只标 player(它们不是 id 互换痛点)。
- **不在此 task 换 tracker**: 本任务只建评测;OC-SORT 等轮换是后续 task。
- **不标全片**: 300 帧够算 IDsw 趋势(07-02 估算),性价比最高。
- **GT 不入仓**: 标注是个人产出,放 `/tmp` 或本地;脚本入仓。

## Open Questions

- 标注工具选 CVAT(重)还是 label-img(轻)还是自写最小 OpenCV 标注器?(Phase 2 定)
- tracks.txt 的 cls 字段:只保留 player 还是要全 cls?(倾向只 player)
