# Test11 team posterior + reject option（2026-08-07）

## Change

旧 `team_cluster_v2.py` 对每个框做二聚类后，再用 track 多数队覆盖整段。这会把 t2 的真实
换人/串人现象隐藏成一个单队标签。新 development candidate：

1. 仅用 isolated box 拟合 robust-scaled two-component diagonal GMM；
2. 每个 observation 保留 component posterior；
3. calibration 低 5% likelihood 写 outlier，posterior <0.9 写 unknown；
4. 用机器 strong-number t27→A#22 定向其 component 为 A，另一 component 按两队假设推断 B；
5. track 只输出独立 summary，不覆盖逐 observation 序列。

## Test11 result

- 输入/守恒：2240 observation、251 张逐张 SHA256 绑定的源帧。
- observation：2090 accepted、150 outlier；本场没有落入 posterior unknown 的观察，但代码和
  无锚测试都保留 unknown/cluster-only 路径。
- track：16 accepted、11 outlier、4 suspected team transition、3 team unknown。
- t27：70/70 A，稳定 accepted。
- t2：A=90、B=73、outlier=7；0–93 主要 A，103–208 主要 B，中间保留 outlier 保护，
  summary=`suspected_team_transition`，不再被多数票抹成 A。
- t17：A=4、outlier=8，outlier fraction=0.667，进入 team/role reject；这不能单独证明 referee。
- t18：A=69、B=5、outlier=9，track summary 稳定 A；号码证据仍只有一次 22，因此不命名。

三次独立运行逐字节一致；test10 未读取；training/production/unseen 均为 false。

## Remaining evidence gap

当前模型阈值为无监督分布门，不是 game-disjoint true-team/role accuracy calibration。下一步需把
pose 肩胯颜色、detector class、号码/roster conflict 与 fixed-colour outlier 联合，并建立真实
team/referee Gold；在此之前只能作为 test11 development candidate 和 splitter 辅助证据。
