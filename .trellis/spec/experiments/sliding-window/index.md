# sliding_window 子目录规范

> 7 个 `patch_sw_vN.py` 版本共存——同一脚本的演进轨迹。**当前最佳版本必须在每次新增时更新本表**。

---

## 版本演进表

| 版本 | 文件 | 状态 | 备注 |
|------|------|------|------|
| v2 | `patch_sw_v2.py` | 已弃用 | 基线版本 |
| v3 | `patch_sw_v3.py` | 已弃用 | |
| v4 | `patch_sw_v4.py` | 已弃用 | |
| v5 | `patch_sw_v5.py` | 已弃用 | |
| v6 | `patch_sw_v6.py` | 已弃用 | |
| v7 | `patch_sw_v7.py` | 已弃用 | |
| v8 | `patch_sw_v8.py` | **当前最佳** | 最后一个有内容的版本 |

> **判断"当前最佳"的规则**：
> 1. 取版本号最大的非空文件（`wc -l` 不为 0）
> 2. 若新版只有 import 桩（未实现），不算"最佳"
> 3. 若新版功能缩减（注释说明"deprecated"），保留前一个稳定版本

---

## 新增版本规则（强制）

新增 `patch_sw_vN+1.py` 时**必须**同步本 spec：

1. 在版本演进表新增一行
2. 若 vN+1 是新最佳 → 把 vN 标 "已弃用"，vN+1 标 "**当前最佳**"
3. 若 vN+1 是 vN 的子集或实验分支 → 在"备注"列说明与 vN 的关系
4. commit 信息必须含 `[sliding-window]` 前缀（如 `feat(sliding-window): v9 加 XX`）

### 反模式（明确禁止）

- 新增 vN+1 但不更新本表 → 等于"实验孤儿"
- 直接编辑旧版本（vN）而非新增 vN+1 → 历史追溯断裂
- 删除中间版本（v3..v7）→ 失去对照参考

---

## 与 consumers 的边界

`sliding_window/` 当前**没有迁出**到 `consumers/`——属于"收敛中"状态。

迁出触发条件（参见 `experiments/index.md` 迁出规则）：
- 当前最佳版本（v8）的功能已稳定 ≥ 3 次运行
- 路径规范化（消除 `/root/autodl-tmp/` 硬编码）
- 参数集合收敛到 ≤ 5 个

---

## Pre-Development Checklist

修改 `sliding_window/` 前必读：

1. 当前最佳版本（v8）的全部代码
2. 版本演进表 + 上一个被弃用版本（理解演化方向）
3. `experiments/index.md` 迁出条件
4. `consumers/scripts/index.md`（迁出时需要遵循的规范）

---

## Quality Check

新增 / 修改版本时自检：

- [ ] 版本演进表已更新
- [ ] commit 信息含 `[sliding-window]` 前缀
- [ ] 若新增版本参数 > 5 个 → 在本 spec 加"参数说明"小节
- [ ] 若路径规范化完成 → 在 `experiments/index.md` 加"即将迁出"标注