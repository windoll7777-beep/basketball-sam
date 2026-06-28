# Implement Plan

## 顺序

### 1. 注册 experiments 包
```bash
# 编辑 .trellis/config.yaml，在 packages.consumers 后加：
# experiments:
#   path: courtstate/experiments
```

### 2. 建 layer 目录
```bash
mkdir -p .trellis/spec/experiments/{sliding-window,sam3-inference,team-clustering,court-calib}
```

### 3. 写 index.md（包入口）
- 包定位："R&D 阶段脚本集，不是稳定路径"
- 4 个子目录职责表
- "实验 → 稳定" 流程图（文字版）
- Pre-Development Checklist（含 `consumers/scripts/index.md` 引用）
- Quality Check（实验代码的特殊要求：版本演进标注 / 硬编码路径警告）

### 4. 写 sliding-window/index.md
- 7 个版本演进表（v2..v8）
- 当前最佳版本判断（基于 `git log` 最后修改时间 + 是否有更新版）
- 演进规则（新增 vN+1 时的强制动作）

### 5. 写 sam3-inference/index.md
- per-frame vs video-predictor 策略对比
- VRAM 累积问题（证据：`sam3_perframe.py:1-3`）
- 与 consumers 包 sam3_run_v9/v10 的边界

### 6. 写 team-clustering/index.md
- 3 个工具职责表
- 输入数据（哪份 tracks.jsonl）
- 输出差异（full vs red）

### 7. 写 court-calib/index.md
- 7 个文件角色分类
- 共享依赖（`CourtDetector`）

### 8. 验证
```bash
grep -R "To be filled\|TODO: fill\|placeholder" .trellis/spec/
python3 .trellis/scripts/get_context.py --mode packages
git status --short .trellis/
```

## 风险

- R1 改 `config.yaml` 是可逆的（git diff 可回滚）
- R5 演进规则强制会引发"加新版本忘改 spec"的失败模式——本任务只立规，不实施

## 回滚

```bash
git checkout .trellis/config.yaml
rm -rf .trellis/spec/experiments
```

## 完成判定

执行 1-7 步；第 8 步全过 → archive task。