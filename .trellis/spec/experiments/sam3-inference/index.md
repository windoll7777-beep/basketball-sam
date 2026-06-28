# sam3_inference 子目录规范

> SAM3 推理策略对比：per-frame 独立 session vs video-predictor 流式传播。两者都在解决同一问题（SAM3 person mask），但 VRAM / 时序一致性权衡不同。

---

## 文件清单

| 文件 | 策略 | VRAM | 时序一致性 | 用途 |
|------|------|------|------------|------|
| `sam3_perframe.py` | per-frame 独立 session | 低 | 无（每帧独立） | 大量帧处理，VRAM 受限 |
| `sam3_mask.py` | 单帧 mask 输出 | 低 | 无 | 单帧调试 |

---

## 两种策略对比

### per-frame（`sam3_perframe.py`）

证据（`sam3_perframe.py:1-3`）：
```
"""SAM3 per-frame person mask: one session per frame, close after.
Avoids video-predictor VRAM accumulation. Each frame is independent.
"""
```

特点：
- 每帧新建 + 关闭 session（`sam3_perframe.py:40-43`）
- VRAM 不累积（关键优势）
- 帧间无时序关联（缺点：抖动大）
- 速度：每帧 ~X 秒（与单帧 session 开销相关）

### video-predictor（参考 `consumers/sam3_run_v9/v10.py`）

- 一次 session 跑完整段视频
- VRAM 累积（`sam3_run_v9.py` 中的 `tr.num_maskmem` 调小可缓解）
- 帧间时序一致（优势：mask 平滑）
- 速度：均摊快（session 开销只一次）

### 选型建议

- VRAM < 16GB → per-frame
- 视频帧数 > 1000 → video-predictor
- 需要 mask 时序稳定 → video-predictor
- 需要调试单帧 → `sam3_mask.py`

---

## 与 consumers 包的边界

**`experiments/sam3_inference/` 和 `consumers/sam3_run_v9.py` / `sam3_run_v10.py` 功能重叠**。

| 维度 | experiments/sam3_inference/ | consumers/sam3_run_v9/v10 |
|------|---------------------------|--------------------------|
| 阶段 | R&D | 稳定 |
| 路径 | 硬编码 `/root/autodl-tmp/`（`sam3_perframe.py:14-19`） | env vars |
| 文档 | docstring 简短说明 | 完整 docstring + comments |
| 错误处理 | 简单 try/except | 更细 |

判断"用哪个"：
- 默认 → `consumers/sam3_run_v10.py`（最新稳定）
- 实验新策略 → `experiments/sam3_inference/` 写新文件
- 验证新策略 → 跑两个对比，结果接近时迁出到 consumers

---

## Pre-Development Checklist

修改前必读：

1. `experiments/index.md` — R&D 阶段总则
2. `consumers/scripts/index.md` — 稳定代码规范（迁出时遵循）
3. `../../spec/consumers/scripts/index.md` — env vs argparse 选择
4. SAM3 官方文档（外部资源）— API 变更

---

## Quality Check

- [ ] VRAM 监控代码存在（`torch.cuda.memory_allocated()`）
- [ ] `predictor.handle_request` 后是否调用 `close_session` 显式释放
- [ ] 单帧失败时是否跳过而非崩溃（参考 `sam3_perframe.py:39` try/except）
- [ ] `flush=True` 用于实时打印进度
- [ ] 路径用 env vars（`SAM3_VIDEO_DIR`、`SAM3_OUT_DIR`），不硬编码 `/root/...`