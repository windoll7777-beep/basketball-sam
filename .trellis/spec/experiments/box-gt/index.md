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
  -> <sequence>/gt/gt.txt
```

原始 prefill 永不覆盖。人工操作只追加到 correction 日志，最终 GT 必须由
同一 prefill 和同一 correction 顺序确定性重放得到。

## 每框身份：`box_key`

`gid` 是人物身份，不是框的唯一标识。同一帧可能因 duplicate/ghost 暂时有两个
相同 `gid` 的预填框，因此所有新 correction 必须用 `box_key` 指向一个具体框。

- 预填框缺少 key 时，按原始 JSON 顺序生成 `p:<frame_idx>:<frame_local_index>`；
- 新增框由 UI 生成 `a:<frame_idx>:<correction_index>`；
- `delete`、`modify`、`relabel` 必须携带目标 `box_key`；
- `relabel` 只改变 `gid`，不得改变 `box_key`；
- 老日志没有 `box_key` 时，仅当该帧目标 gid 唯一才允许回放；存在多个候选必须
  fail closed，告警并跳过，禁止默认修改第一个框。

示例：

```json
{"frame_idx":40,"op":"delete","box_key":"p:40:2","gid":7,"box":[60,60,80,80]}
{"frame_idx":41,"op":"relabel","box_key":"p:41:0","old_gid":7,"gid":22,"box":[1,2,30,60]}
```

## 身份与状态

- `gid > 0`：具体人物身份；
- `gid = 0`：审核员无法确定身份，不得强制猜测；
- 同一时刻同一 `gid > 0` 最终只能保留一个框；
- duplicate/ghost 应在 UI 中分别处理，不能仅靠 gid 级操作批量删除；
- 新人物可使用高于当前 identity 表最大值的新 gid，之后再由身份层正名。

## 文件边界

- Git 只保存工具、模板、测试和不含隐私的说明；
- 视频帧、人工 GT、缩略图和 corrections 保存在产物库，不进入仓库；
- `ui_template.html` 中的 JSON marker 必须全部由 builder 替换；
- 输出 MOT frame 是每个窗口内 1-indexed，源 `frame_idx` 保持在 correction 中。

## Pre-Development Checklist

1. 阅读 `experiments/index.md` 和 `consumers/scripts/index.md`；
2. 阅读当前总任务的 GT/身份输出契约；
3. 修改 correction schema 前，搜索 UI、replay、测试和已导出日志的所有消费者；
4. 保持旧日志兼容；无法无歧义兼容时必须 fail closed。

## Quality Check

- [ ] `synth_mot_gt.py --selftest` 覆盖 add/modify/delete/relabel；
- [ ] prepare 阶段绑定 video/tracklets/identities/detections checksum；
- [ ] selftest 覆盖同帧重复 gid，证明 `box_key` 精确命中目标；
- [ ] 老日志遇到重复 gid 时不会静默修改错误框；
- [ ] 用合成图片完成 package build，HTML 不残留 JSON marker；
- [ ] 注入后的 JavaScript 通过语法检查；
- [ ] MOT GT frame/id/xywh 行数和窗口 1-indexed 规则通过 smoke；
- [ ] 不把真实帧、人工身份数据或 corrections 提交到 Git。

## 迁出条件

连续三个真实窗口完成 build → review → export → replay → TrackEval round-trip，
且 correction schema 不再变化后，再将稳定 contract/decoder 迁入 `consumers/` 或
后续正式 `qa/` 包；原实验实现保留作对照。
