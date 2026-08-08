# Court homography 精度问题发现（2026-08-08）

## 背景

test9 court-space pipeline 跑通后（见 `2026-08-08-court-coordinate-test9-end-to-end.md`），
用 `kali_court.draw_full_court` 把 FIBA 球场线投影到原画，请 owner 目检贴合度。

## 关键发现：homography 不准（owner 目检确认）

- **test9 frame0：绿色 FIBA 球场线未贴合真实地板线**（owner 判断"不准"）。
- **court-space-smoke（production-chain-500，以前的 baseline 参考）同样不贴**——owner 对比
  smoke vs test9 并排图后判断"两边都不贴"。

这是**情况 A**：KaliCalib 标定本身精度不够，**不是我跑 test9 的配置错误**（smoke 是以前
别人跑的参考，也不贴）。

## 排查

- H 方向核对正确：court_H.jsonl 的 H 是 template(cm)→frame(px)，`draw_full_court` 直接用、
  `project_foot_to_court` 用 inv(H)，方向一致，**不是 H 方向 bug**。
- 数值层面：test9 inside 坐标 93% 在 FIBA 范围 [0,2800]×[0,1500]，7% 轻微超界（边缘几十 cm），
  范围合理；但"数值在范围内"不等于"位置准"——目检是黄金标准。
- `kali_court.py` 声称 "Validated on 48/49 CBA frames across 15 venues"，但 smoke 也不贴，
  说明该 validation 可能是关键点重投影精度（数值），非全场线视觉贴合（人眼）。

## 含义（对 role / identity）

- court 坐标作为 **advisory 软证据**仍可保留（趋势/粗位置可能有用），但**不能作硬证据**：
  位置不准会导致 role 拒识（裁判位置）、court 连续性约束、坐标输出都不可靠。
- 这与 SESSION_HANDOFF §7 Phase D 一致："坏 homography 自动关掉 court hard constraint"。
  当前 test9 的 homography 质量就属于"该关掉 court hard constraint"的情况。

## 待决策（不继续深挖 KaliCalib 标定质量）

继续提升 court 精度是个大方向（可能要重训/调参/换标定方法/手工标定关键帧），超出"补 court
坐标"范围。选项：

1. court 暂停，坐标作 advisory 保留，role 拒识回到"无 court"的多证据联合。
2. 投入改进 KaliCalib（调研/调参/手工 ref_frame）——大任务。
3. 转其他方向（named-number / 补 test3-4 / 全局身份图）。

全程 `test10_opened=false`，未改 production 默认。
