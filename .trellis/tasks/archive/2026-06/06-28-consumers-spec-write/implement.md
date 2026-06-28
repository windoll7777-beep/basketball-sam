# Implement Plan

## 顺序

1. **删模板**
   ```bash
   rm -rf .trellis/spec/backend .trellis/spec/frontend
   ```

2. **建包目录**
   ```bash
   mkdir -p .trellis/spec/consumers
   ```

3. **写 index.md**（入口）
   - 包定位：CV/视频分析脚本工具集
   - 文件清单（11 个）+ 1 行职责
   - Pre-Development Checklist（修改前必读 script-conventions + tracks-io）
   - Quality Check（不改 print/logging 不动 TrackRecord）

4. **写 script-conventions.md**
   - env vs argparse 选择标准（基于 overlay_tracks vs sam3_overlay 证据）
   - print 用法（flush=True，状态行）
   - main() + sys.exit 模式
   - 类型注解完整覆盖

5. **写 tracks-io.md**
   - 写：复用 `tracks_writer.TrackRecord`（frozen=True）
   - 读：按 frame_idx 索引，按 obj_id 分组
   - jsonl 一行一 record，UTF-8，ensure_ascii=False
   - 反模式：overlay_tracks.py:73-76 裸 dict 读取（明确禁止）

6. **验证**
   ```bash
   grep -R "To be filled\|TODO: fill\|placeholder" .trellis/spec
   python3 .trellis/scripts/get_context.py --mode packages
   git status --short .trellis/spec/
   ```

## 风险

- R1 删 backend / frontend 是不可逆动作——已通过备份 `cp -r .trellis/spec{,.bak-20260628}` 兜底
- 后续 task 可能引用 backend / frontend layer 名——本次不动 task，仅 spec

## 回滚

```bash
rm -rf .trellis/spec/consumers
mv .trellis/spec.bak-20260628/* .trellis/spec/
rmdir .trellis/spec.bak-20260628
```

## 完成判定

执行 1-5 步；第 6 步全部通过 → archive task。