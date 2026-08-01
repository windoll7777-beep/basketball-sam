# Court-space pipeline 编排合同

> 适用范围:`courtstate/experiments/hota_eval/run_court_space_pipeline.py`——
> tracklets → 场上坐标时序的端到端编排器。远端 GPU 检测跟踪
> (`consumers/rfdetr_botsort_run.py`)是前置输入,不在编排范围内。
> 相邻合同:`h-temporal-smoothing.md`(H 平滑 opt-in,由 `--h-smooth` 透传)。

## 1. Scope / Trigger

- 已有远端产物 tracklets.jsonl 与视频,需要把 detect_shots → court_project_tracklets
  → tracklet_summary → associate_global_motion → 汇总 player_court_tracks 的手工
  env+/tmp 衔接串成一条带合同的命令时触发。
- 生产默认永远 motion-only:编排器不得打开任何 appearance/ReID 开关。

## 2. Signatures

```text
run_court_space_pipeline.py
  --video PATH --tracklets PATH [--shots PATH] --output-dir DIR
  [--h-smooth] [--model PATH] [--kali-root DIR] [--device cuda]
```

退出码:`0` 成功;`2` fail-closed(tracklets 合同违规、shots 不符、Kali 资产
缺失、stage 输出 schema 不符、H 全 null、输出目录已存在)。

stage 子目录:`01-shots/` `02-court-project/` `03-tracklet-summary/`
`04-associate/` `05-aggregate/`,外加 `run_manifest.json`。

## 3. Contracts

- tracklets 输入合同:必需字段 shot_id/tracklet_id/frame_idx/x1/y1/x2/y2/cls;
  (shot_id, tracklet_id, frame_idx) 必须唯一;校验失败 exit 2 且不进入任何 stage。
- shots:提供 `--shots` 时校验 schema(shot_id/start_frame/end_frame/kind,kind ∈
  live|nonlive|unknown)并以 status=provided 绑定 sha256;未提供时由 tracklets 物化
  detections.jsonl 并运行 detect_shots。tracklets 引用的 shot_id 必须存在于 shots,
  非 live shot 的处理与下游一致(不过滤,tracklets 覆盖范围即处理范围)。
- Kali 资产(--model 文件、--kali-root 目录)缺失 → 环境问题 fail-closed;某 shot
  标定无效按 h-temporal-smoothing 合同降级(坐标 null + provenance)不中断,但
  court_project 输出全部 court_region=unknown 时判定 H 整体失效,exit 2,不得静默
  全 null。
- stage 间校验:每 stage 开始前校验上一 stage 输出存在且 schema 符合预期
  (court_project 行数 == tracklets 行数且含 court_x/court_y/court_region;
  tracklet_summary 非空含 tracklet_key;tracks_global 含 tracklet_key/global_id;
  tracks_associated 行数 == court_project 行数),不符即停在该 stage,不写
  run_manifest.json。
- run_manifest.json 记录每 stage 的输入/输出 sha256 与 env 快照;output_dir 内部
  文件一律相对路径记录,外部输入(video/tracklets/shots)记绝对路径,保证双跑
  逐字节一致。
- motion-only 硬守卫:注入任何 stage 的 env 含 APPEARANCE/REID/_APP 字样即
  PipelineError;associate stage 只传 ASSOC_IN/ASSOC_TRACKLETS/ASSOC_OUT_DIR,
  其余沿用脚本默认(motion-only 生产口径)。
- 汇总 `player_court_tracks.jsonl`:只含已分配 global_id 的行,按
  (global_id, shot_id, frame_idx) 稳定排序,字段 global_id/shot_id/tracklet_id/
  frame_idx/court_x/court_y/court_region,平滑开启时透传 h_source;未分配行计数到
  summary.unassigned_rows。
- 输出根目录已存在拒绝覆盖;无时间戳;相同输入双跑逐字节一致。

## 4. Validation & Error Matrix

- tracklets 缺字段/键非整数/重复 (shot,tracklet,frame) -> exit 2,不进 stage 1。
- shots 缺字段/kind 非法/tracklets 引用未知 shot_id -> exit 2。
- --model/--kali-root 缺失 -> exit 2(环境问题,不降级)。
- 任一 stage 脚本退出码非 0,或输出缺失/行数不符/缺必需字段 -> exit 2,停在该
  stage。
- court_project 全 unknown(H 整体失效)-> exit 2;部分 shot null -> 降级继续。
- env 注入 appearance/ReID 类开关 -> exit 2(motion-only 守卫)。
- 输出目录已存在 -> exit 2,目录内容保持原样。

## 5. Good / Base / Bad Cases

- Good:tracklets + 提供 shots + --h-smooth -> 五 stage 完成,manifest 校验链
  完整,player_court_tracks 带 h_source=sampled/interpolated。
- Base:未提供 shots -> 01-shots 由 tracklets 物化 detections 后跑 detect_shots。
- Base:某 shot 标定无效 -> 该 shot 行 court null + provenance,其余 shot 正常,
  整片不中断。
- Bad:Kali 权重路径不存在还继续跑,产出全 null 坐标冒充正常结果。
- Bad:为提关联率在编排器里加 ASSOC_USE_APP=1,破坏 motion-only 生产默认。

## 6. Tests Required

- 全链路 stub 跑通 + manifest checksum 链(每 stage 输入/输出 sha 等于实际文件)。
- tracklets 缺字段/重复键 -> exit 2 且不进 stage;stage 输出 schema 不符 -> 停在
  该 stage;输出目录已存在拒绝覆盖;双跑逐字节一致。
- motion-only 断言:守卫拒绝 APPEARANCE/REID/_APP env;全链路 env 快照扫描无
  此类开关。
- shots provided 绑定、tracklets 引用未知 shot_id、H 全 null、Kali 资产缺失、
  CLI 失败码。

## 7. Wrong vs Correct

```text
Wrong:  上一 stage 输出没校验就往下跑;环境缺资产时静默全 null;顺手开 ReID
Correct: 每 stage 先验 schema 再继续;环境问题 fail-closed;motion-only 硬守卫
```
