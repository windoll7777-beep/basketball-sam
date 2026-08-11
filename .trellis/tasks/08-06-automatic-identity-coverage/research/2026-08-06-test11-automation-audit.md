# Test11 自动化方向审计（2026-08-06）

## 结论

安全基线必须保留，但下一步不能围绕人工队列展开。最直接的自动覆盖损失来自两个方向：

1. subject-safe 后 `t27` 仍有 12/12 个完整 22，却被“整段连续帧只算一个 bout”过度压缩；
2. team 多数错误实际暴露 raw track 污染，尤其 `t2`，不能靠强制单队修补。

## Test11 subject-safe replay

输入：

- `/Users/zhangwendong/Downloads/test11.mp4`
- `outputs/test11-anchor/orientation-scores.jsonl`
- `outputs/test11-anchor/tracklets.jsonl`
- `outputs/test11-anchor/votes-digits.jsonl`

命令核心：

```bash
.venv/bin/python courtstate/experiments/hota_eval/track_atoms/number_anchor_pipeline.py build-crops \
  --game test11 \
  --scores outputs/test11-anchor/orientation-scores.jsonl \
  --tracklets outputs/test11-anchor/tracklets.jsonl \
  --video /Users/zhangwendong/Downloads/test11.mp4 \
  --out-dir outputs/test11-auto-audit/crops-v2 \
  --k 30 --max-neighbor-overlap 0.10
```

结果：316 safe crops，248 rejected；24/34 tracklets 至少保留一帧。

关键轨：

| track | safe rows | safe full reads | 结论 |
|---|---:|---|---|
| t27 | 12 | `22×12` | 足够形成机器强锚；现 bout 门过严 |
| t2 | 7 | 无完整两位数 | subject-safety 删除了纠缠阶段伪 22 |
| t18 | 4 | `22×1` | 证据不足，不锁 |
| t17 | 12 | `21×5, 11×1` | 号码强但对象是裁判，必须由 role gate 阻断 |
| t5 | 15 | `11×4, 19,21,83` | 完整号码冲突，疑似污染/误读，不锁 |

## Team sequence

- 34 条 track 中 31 条多数比例 ≥0.80；只有 t2、t3、t14 低于 0.80。
- t2：A=99、B=71，top fraction=0.582。人工事实说明这不是简单 team 噪声，而是前后多人污染。
- 强制 per-id 单队会把污染隐藏成一个看似稳定标签；应保留 per-observation posterior 并进入多证据切轨。

## Existing drift detector baseline

在 test3/5/6/7/8/9 的 production team tracks + Gold component rows上重放默认
`detect_contiguous_track_drift.py`：

| 类别 | candidate 数 |
|---|---:|
| 左右稳定帧属于同一 Gold component | 30 |
| 左右属于不同 component | 2 |
| Gold unknown 或窗口外，无法判定 | 55 |

test11 默认 detector 能在 t2 frame 167 处提出 team+colour change 候选，但六场 Gold 的可判精度说明它不能直接自动切轨。下一版必须联合号码、运动、遮挡和 pose 区域证据，并做 game-disjoint promotion gate。

## Product interpretation

- 机器主流程：pure segment → anonymous identity → jersey/roster named identity。
- 人工辅助：离线 Gold、held 验收、最终少量尾部；不是逐轨完成主流程。
- test10 未读取。
