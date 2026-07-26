# box_gt — 密集框级身份真值修正契约

> 位置：`courtstate/experiments/hota_eval/box_gt/`。当前处于 R&D 阶段，负责把
> 生产预填框打包为人工修正界面，并将 append-only correction 重放为 MOT GT。

## 数据流

```text
immutable prefill + frames + identities
  -> prepare_box_gt_window.py (frozen artifacts -> review inputs)
  -> build_box_gt_package.py
  -> index.html / localStorage corrections
  -> corrections.jsonl
  -> synth_mot_gt.py
  -> <sequence>/gt/gt.txt + reviewed_boxes.jsonl + review_summary.json
  -> audit_box_gt_gaps.py (advisory optical-flow report; never corrections)
```

原始 prefill 永不覆盖。人工操作只追加到 correction 日志，最终 GT 必须由
同一 prefill 和同一 correction 顺序确定性重放得到。

## 每框身份：`box_key`

`gid` 是人物身份，不是框的唯一标识。同一帧可能因 duplicate/ghost 暂时有两个
相同 `gid` 的预填框，因此所有新 correction 必须用 `box_key` 指向一个具体框。

- 预填框缺少 key 时，按原始 JSON 顺序生成 `p:<frame_idx>:<frame_local_index>`；
- 新增框由 UI 生成 `a:<frame_idx>:<correction_index>`；
- `delete`、`modify`、`relabel`、`attrs` 必须携带目标 `box_key`；
- `relabel` 只改变 `gid`，不得改变 `box_key`；
- 老日志没有 `box_key` 时，仅当该帧目标 gid 唯一才允许回放；存在多个候选必须
  fail closed，告警并跳过，禁止默认修改第一个框。

示例：

```json
{"frame_idx":40,"op":"delete","box_key":"p:40:2","gid":7,"box":[60,60,80,80],"reason":"duplicate"}
{"frame_idx":41,"op":"relabel","box_key":"p:41:0","old_gid":7,"gid":22,"box":[1,2,30,60]}
{"frame_idx":41,"op":"attrs","box_key":"p:41:0","gid":22,"attrs":{"team":"A","role":"player","visibility":"partial","occlusion":"heavy","ghost":false,"duplicate":false}}
{"frame_idx":41,"op":"frame_status","status":"reviewed"}
```

## 身份与状态

- `gid > 0`：具体人物身份；
- `gid = 0`：审核员无法确定身份，不得强制猜测；
- 同一时刻同一 `gid > 0` 最终只能保留一个框；
- duplicate/ghost 应在 UI 中分别处理，不能仅靠 gid 级操作批量删除；
- 新人物可使用高于当前 identity 表最大值的新 gid，之后再由身份层正名。
- atom-safe 页面允许把一次 relabel 展开为同一 `track_atom_id` 的逐框 append-only
  corrections；展开前必须检查所有目标帧的同 gid 双占，任一冲突则整段 fail closed。
- 整段 relabel 不等于逐帧视觉审核，不得自动写 `frame_status=reviewed`。

## 属性与审核覆盖

- prefill 的 `team` 必须来自 identity 表，作为稳定审核默认；逐帧 tracklet 分类仅写入
  `observed_team` 供审计，禁止让遮挡时的分类抖动直接改变 Gold 默认队伍；
- `attrs` 保存 `team`、`role`、`visibility`、`occlusion`、`ghost` 和
  `duplicate`；非法枚举和未知字段必须拒绝回放；
- 新 `delete` 必须从 `duplicate/ghost/not_target/other` 选择原因；老日志无原因时
  仍可回放，但在摘要中记为 `legacy_unspecified`；
- `frame_status=reviewed` 是审核员已经看过整帧的显式证据。修改过某个框不等于
  整帧完成，UI 进度只统计 reviewed 帧；
- `reviewed_boxes.jsonl` 保存重放后的每个有效框、属性和该帧的 reviewed 状态；
- `applied_corrections.jsonl` 固化实际参与 replay 的事件顺序；
- `review_summary.json` 至少报告总帧、已审帧、未审帧、有效框、gid=0 框数和
  分原因删除统计；
- replay 应传入 prepare 阶段的 `manifest.json`，以保留“该帧确实存在但预填为零框”
  的帧；correction 指向窗口外帧必须 fail closed；
- `frame_status` 和 `attrs` 不改变 MOT 几何输出，但属于 Gold 数据的一部分，后续
  可见性建模、遮挡恢复和自训练门控不得丢弃。

## 缺口审计

`audit_box_gt_gaps.py` 只生成审核优先级，不得生成 correction 或
`frame_status=reviewed`：

- 从缺口前后两个 identity anchor 分别运行 LK 光流，比较双向传播框 IoU；
- 将融合框与冻结的 detection candidates 对齐；
- candidate 与当前帧任一已有球员框高度重叠时，不得列为安全建议；
- 边界缺口、超长缺口、光流失败和门限不足统一保留给人工/mask 小窗审核；
- 即使报告为 `suggested_for_visual_review`，也必须看原帧后才可写 correction；
- 报告必须声明 `advisory_only=true`，不能被训练数据加载器当成 Gold。

## 文件边界

- Git 只保存工具、模板、测试和不含隐私的说明；
- 视频帧、人工 GT、缩略图和 corrections 保存在产物库，不进入仓库；
- `ui_template.html` 中的 JSON marker 必须全部由 builder 替换；
- localStorage 命名空间必须绑定精确的 prefill + identities 内容指纹，禁止仅凭帧范围和
  行数复用缓存；重建身份体系后不得载入旧 corrections；
- 输出 MOT frame 是每个窗口内 1-indexed，源 `frame_idx` 保持在 correction 中。

## Pre-Development Checklist

1. 阅读 `experiments/index.md` 和 `consumers/scripts/index.md`；
2. 阅读当前总任务的 GT/身份输出契约；
3. 修改 correction schema 前，搜索 UI、replay、测试和已导出日志的所有消费者；
4. 保持旧日志兼容；无法无歧义兼容时必须 fail closed。

## Quality Check

- [ ] `synth_mot_gt.py --selftest` 覆盖 add/modify/delete/relabel/attrs/frame_status；
- [ ] prepare 阶段绑定 video/tracklets/identities/detections checksum；
- [ ] selftest 覆盖同帧重复 gid，证明 `box_key` 精确命中目标；
- [ ] 老日志遇到重复 gid 时不会静默修改错误框；
- [ ] 用合成图片完成 package build，HTML 不残留 JSON marker；
- [ ] 修改 prefill 或 identities 后 dataset ID 必须变化，旧浏览器缓存不会串入新包；
- [ ] 注入后的 JavaScript 通过语法检查；
- [ ] MOT GT frame/id/xywh 行数和窗口 1-indexed 规则通过 smoke；
- [ ] 修改但未确认的帧仍计为 unreviewed，review summary 可阻止不完整数据晋升；
- [ ] 光流审计的双向一致合成样例通过，且与已有球员框重叠的候选不会被建议；
- [ ] 不把真实帧、人工身份数据或 corrections 提交到 Git。

## 迁出条件

连续三个真实窗口完成 build → review → export → replay → TrackEval round-trip，
且 correction schema 不再变化后，再将稳定 contract/decoder 迁入 `consumers/` 或
后续正式 `qa/` 包；原实验实现保留作对照。
