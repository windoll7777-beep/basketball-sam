# 固化 v46 → 正式模块 spec（2026-08-11）

## 目标
把 `/tmp/v46.py`（实验脚本，已用户验收 v46 为最佳）固化进正式模块
`courtstate/experiments/court_calib/anchor_flow_court.py`，替换当前有数值发散 bug
的"链式递推"实现。

## v46 算法（要固化的，逐条）
1. **每帧 USAC_ACCURATE 拟合 H**（template cm → frame px），记录 inl/err
2. **几何健全性门**（关键！修 test5 收缩）：
   - 四角边长 30–5000px，对边比 <4
   - 面积 2e4–3e6，凸四边形，中心在画面附近
   - 长宽比 0.25–4.0
   - 相对 shot 早期参考：面积 [0.5,2.0]×，长宽比 [0.55,1.80]×
3. **一致锚链生长**：从质量最高 seed 向两端长，相邻锚每帧四角位移 ≤12px
   且几何在范围内才纳入（拒坏锚，不挖空）
4. **无长 hold**（修全场快扫）：
   - 首锚之前 / 末锚之后 → 光流从锚点双向外推跟随镜头
   - 锚间 → 光流递推 + 两端锚四角 smoothstep 几何约束混合
   - 只在光流确实失效时才短 hold（≤8帧）
5. **帧间封顶** 20px（防残余尖刺）
6. **连续段中值平滑**（窗口±7，不跨 unavailable）
7. **nonlive 段不产 H**
8. **三分弧方向 fix**（已在 kali_court.py，保留）
9. **player mask** 屏蔽光流特征点（player/referee 框外才取特征）

## 固化要求
- 替换 `anchor_flow_court.py` 的核心 `estimate_anchor_flow_homography`
- 保留纯函数风格、依赖反转、`AnchorFlowParams` dataclass（frozen）
- 几何门、一致链、光流填充、封顶、平滑 都拆成可单测纯函数
- h_source 枚举：anchored | flowed | interpolated | held | unavailable
- 确定性：cv2.setRNGSeed，无随机，双跑逐字节一致
- fail-closed：无锚 → status=no_valid_anchor，逐帧 unavailable，不编造 H
- test10 守卫（模块不含 test10 路径/常量）
- advisory_only=true, gold_eligible=false, test10_opened=false

## 测试要更新
`test_anchor_flow_court.py` 加：
- 几何门：塌缩/爆炸 H 被拒
- 一致链：坏锚被拒、好锚纳入
- 光流填充：无长 hold（首尾外推）
- 封顶：大跳被截断
- 平滑：跨 unavailable 不平滑

## 回归验证（bb198 远端）
test5/6/7/8/9 + test3/4/11：帧间 disp ≤20px，held 帧数低，
全程无闪、无大跳、test5 不收缩、test4 全场转换跟得上。

## 约束
- .venv/bin/python（本地测试）；远端 bb198 /home/d0ng/venv/bin/python
- test10 严格密封
- 不 git reset --hard / clean / 覆盖他人产物 / 擅自 commit
- 路径走 argparse/env，不硬编码 /Users 或 /home/d0ng

## 非目标
- 接 court_project pipeline（后续任务）
- 接 joiner 产 tracklets_court（后续）
- 学习型检测（被禁）
