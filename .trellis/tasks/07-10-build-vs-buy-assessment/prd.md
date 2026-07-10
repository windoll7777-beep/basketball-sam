# 并行研究：Build vs Buy 商业方案核验

## Goal

低成本确认是否存在可直接处理“已有 CBA 单路 720P 转播视频”的商业球员追踪产品/API，并与自研路线比较 12 个月总拥有成本。只做公开资料、问题清单和决策模板，不代表用户对外联系。

## Requirements

- 候选至少覆盖 Genius Sports/Second Spectrum、Hudl/Synergy、PlaySight，以及能够证明支持篮球的其他供应商。
- 必须区分：
  - 需要场馆安装多机位硬件；
  - 只做自动转播；
  - 可接收既有单路 broadcast feed；
  - 可输出逐帧 player/ball coordinates 与身份；
  - 仅提供封闭 SaaS 分析结果。
- 对每个候选记录：输入条件、输出 schema/API、历史客户、部署区域、CBA/中国支持、延迟、数据归属、价格公开性、POC 可行性。
- 不把营销中的“AI tracking”自动解释为可导出生产级轨迹数据。
- 价格未知时写 unknown，并提供询价问题；禁止编造报价。
- 输出 build/buy/hybrid 三种 12 个月 TCO 模板。

## Acceptance Criteria

- [ ] 有证据链接的供应商能力矩阵。
- [ ] 明确哪些方案依赖专用场馆硬件，不能替代当前 raw-video 管线。
- [ ] 选出最多 2 个值得询问 POC 的候选，或明确“无可用候选”。
- [ ] 形成不超过 15 个问题的供应商问卷。
- [ ] 输出 build/buy/hybrid 决策阈值，不做未经授权的外部联系。

