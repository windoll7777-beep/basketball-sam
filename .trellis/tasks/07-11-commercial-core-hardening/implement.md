# E3 Implementation

1. 对当前依赖和权重生成 SBOM/BOM。
2. 先做 license decision，不在 AGPL 路径上继续扩大稳定代码。
3. 选择最小可交付 pipeline，定义 CLI/env/config。
4. 从 experiments 迁入 consumers，补 DTO、tests、resume、manifest 和 logging。
5. 用 E2 frozen clip 做 regression。
6. 写部署/恢复/数据保留 runbook。
7. 依据质量、人工成本和许可证做最终 Go/No-Go。

