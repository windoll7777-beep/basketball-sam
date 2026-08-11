# court_calib 子目录规范

> 7 个文件，3 类实验：cba 数据实验、kali 标定、mask inpaint。共享 `CourtDetector` 依赖。
> 附:`h-temporal-smoothing.md` —— `court_project_tracklets.py` opt-in H 时序平滑合同
> (median+MAD 异常剔除、最近有效插值、有效不足回退代表 H;默认行为逐字节兼容)。
> `court-space-pipeline.md` —— tracklets → 场上坐标时序的端到端编排合同
> (shots → court_project → tracklet_summary → associate → 汇总;stage 间 schema
> 校验、motion-only 硬守卫、Kali 资产缺失 fail-closed)。
> `v46-advisory-join.md` —— v46 逐帧 H → observation court 坐标 → checksum-bound
> advisory package 的 opt-in 接入合同（exact frame join、unavailable 不回填）。

---

## 文件清单

| 文件 | 子类别 | 职责 |
|------|--------|------|
| `cba_top_pick.py` | cba | 从 CBA 数据挑代表性帧 |
| `cba_audit_frames.py` | cba | 审计 cba 帧 |
| `cba_visual_audit.py` | cba | 可视化审计 |
| `court_with_mask.py` | mask inpaint | person mask 移除 → court detect（验证 mask 是否影响 H 估计） |
| `kali_infer.py` | kali | kali 模型推理 |
| `kali_infer_full.py` | kali | kali 全量推理 |
| `test_court_v2.py` | 测试 | court v2 的测试（虽然文件名带 test，但本质是 audit） |

---

## 共享依赖

所有 cba_* / court_with_mask.py 都依赖 `consumers/court_detector.py:13` 的 `CourtDetector`：

```python
from courtstate.consumers.court_detector import CourtDetector, render_template
```

证据：`court_with_mask.py:13`。

注意 `sys.path.insert(0, "/Users/d0ng/basketball-sam")` 这种硬编码（`court_with_mask.py:12`）—— 其他机器跑不动。

**修复方向**：用相对路径或 `python -m courtstate.experiments.court_calib.xxx`。

---

## 三类实验对比

### cba 系列（3 个）
- 输入：CBA 比赛视频帧（`/tmp/cba_top/`，`court_with_mask.py:15`）
- 输出：帧审计结果（v/h/wood/line/H 矩阵）
- 工具：`cba_top_pick.py` 选帧 → `cba_audit_frames.py` 跑 → `cba_visual_audit.py` 出图
- 状态：探索性，不稳定

### kali 系列（2 个）
- 输入：kali 数据集帧
- 输出：标定参数
- 工具：`kali_infer.py` 单次推理 → `kali_infer_full.py` 全量
- 状态：相对稳定

### court_with_mask（1 个）
- 输入：cba 帧 + person mask（来自 `experiments/sam3_inference/sam3_perframe.py`）
- 输出：masked vs raw 的 court detection 对比
- 用途：验证"球员移除能否提升 court 标定精度"
- 状态：单实验，可丢弃

### test_court_v2.py（1 个）
- 文件名带 test 但实际是 audit
- 应该是 audit 脚本（不是 pytest 测试）

---

## 与 consumers 的边界

`court_calib/` 整体**未迁出**——实验阶段。但 `consumers/court_detector.py` 是稳定路径，作为依赖调用。

如果将来 court 标定收敛：
- 把 cba 系列拆成"frame audit + matrix analysis"两个工具
- 路径规范化后迁出到 `consumers/`
- 保留 experiments 原文件做对照

---

## Pre-Development Checklist

修改前必读：

1. `consumers/` 包的 CourtDetector 接口
2. `experiments/sam3-inference/index.md`（mask 来源）
3. `experiments/index.md` 迁出条件

---

## Quality Check

- [ ] `sys.path.insert(0, "/Users/d0ng/...")` 路径硬编码已标注 issue
- [ ] 输出路径用 env 或 argparse
- [ ] `CourtDetector` 异常时记录具体帧 tag，便于人工检查
- [ ] 不修改 `consumers/court_detector.py`（只读依赖）
- [ ] 大批量帧处理时分批（避免一次性 `sorted(glob.glob(...))` 加载到内存再 filter）
