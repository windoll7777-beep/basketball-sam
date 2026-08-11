# v46 court advisory join 实施计划

## 1. 合同与测试先行

- [x] 为逐帧 v46 H loader/validator 写单测。
- [x] 为精确 frame join、unavailable、outside、缺帧、重复帧和非法 H 写单测。
- [x] 为 manifest 安全标志、checksum、拒绝覆盖和双跑确定性写单测。

## 2. 最小实现

- [x] 增加显式 opt-in 的 v46 H 输入适配层；不修改 `anchor_flow_court.py` 算法。
- [x] 复用 `project_foot_to_court_status` 生成逐 observation court rows。
- [x] 让 `join_court_coordinates.py` 保留逐帧 `h_source` 并绑定 v46 provenance。
- [x] 默认旧路径不传新参数时保持兼容。

## 3. 本地验证

```bash
.venv/bin/python -m pytest -q courtstate/experiments/court_calib/test_anchor_flow_court.py
.venv/bin/python -m pytest -q courtstate/experiments/hota_eval/track_atoms/test_join_court_coordinates.py
.venv/bin/python -m pytest -q courtstate/experiments/hota_eval/test_association.py
.venv/bin/python -m pytest -q courtstate
git diff --check
python3 ./.trellis/scripts/task.py validate 08-11-08-11-v46-court-advisory-join
```

## 4. 开发场次 rollout

- [x] 先跑 1 场 dry-run，验证行数、join key、inside/outside/unknown、source coverage。
- [x] 合同检查通过后扩到其余 4 场。
- [x] 对 5 场输出 SHA256 与指标表；所有目录均为新建。

## 停止条件

- 任何默认路径回归、逐帧错位、全 unavailable、checksum 不一致或 sealed-data 风险都立即
  停止，不通过降阈值、nearest-H 或算法调参绕过。
