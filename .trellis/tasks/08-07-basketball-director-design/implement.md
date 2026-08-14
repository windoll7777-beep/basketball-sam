# implement.md — basketball-director 阶段 0 MVP 执行计划

> 顺序遵循 design.md 管道依赖:先底座(io/models/单测 fixtures),再按阶段 1→4 逐模块,
> 每模块先单测后实现(TDD)。最后端到端 + 素材重跑。

## 前置:仓库脚手架(不阻塞,先建)

1. `/Users/zhangwendong/basketball-director` 已 `git init`(分支 main)。
2. 建 `pyproject.toml`:依赖 `opencv-python`、`numpy`、`pillow`;dev: `pytest`、`pytest-cov`、`ruff`。
   **禁止** torch/ultralytics/sam(AC-6)。
3. 建目录骨架(design.md「目录结构」);`director/models.py` 落三个 frozen dataclass。
4. 接入 Trellis spec(Open Question 2,建议接):`cp -r` basketball-sam 的 `.trellis/` 或最小化自建。
5. README 写清「阶段 0 = 后处理虚拟导播」「依赖 sam 的 tracks.jsonl + kp_h.jsonl 契约」。

## 阶段1 ball_smoother(R1 / AC-1)← 第一个核心模块

- [ ] `tests/test_ball_smoother.py` 先写(RED):合成「球丢失 N 帧仍连续」「飞点剔除」「长丢不补」。
- [ ] `director/ball_smoother.py`:Kalman(恒速)+ 缺帧预测(≤N)+ 速度一致性剔飞点。
- [ ] GREEN;`pytest tests/test_ball_smoother.py` 过。

**验证命令**:`pytest -m unit tests/test_ball_smoother.py`

## 阶段2 possession_resolver(R2 / AC-2)

- [ ] `tests/test_possession_resolver.py` 先写:合成「平滑球+球员」→ 持球人 = 最近者;
      球短暂丢 → 保持上一帧持球人(连续性);球长丢 → `ball_handler_id=None`。
- [ ] `director/possession_resolver.py`:最近框 + 滑窗投票 + 丢失连续性。
- [ ] GREEN。

**验证命令**:`pytest -m unit tests/test_possession_resolver.py`

## 阶段3 director 导播决策(R3 / AC-3)

- [ ] `tests/test_director.py` 先写:持球人→锚点对准+球加权;靠边→偏移;高速→拉广;
      `ball_handler_id=None`→退质心+广角兜底(降级测试);EWMA 平滑无帧间跳变。
- [ ] `director/director.py`。
- [ ] GREEN。

**验证命令**:`pytest -m unit tests/test_director.py`

## 阶段4 renderer(R4 / AC-4)

- [ ] `tests/test_renderer.py` 先写:合成小视频 + 合成 Shot → 断言输出 1080p/16:9、
      zoom 可配、PIP 开关切换可见(用合成帧避免依赖真视频)。
- [ ] `director/renderer.py`:OpenCV 裁窗 + resize + PIP(可选)。
- [ ] GREEN。

**验证命令**:`pytest -m unit tests/test_renderer.py`

## 素材准备(R6 / D5)— 与阶段1并行可做

- [ ] 用 sam 重跑一段 clip(建议 test11),开启 ball 类别 → 产带球 `tracks.jsonl`。
- [ ] 对同 clip 跑 `court_keypoint_calib.py`(设 `KP_OUT`)→ 产 `kp_h.jsonl`。
- [ ] 拷贝原视频 clip 到 director 的 `tests/fixtures/` 旁(或记路径)。

## 端到端(AC-5)

- [ ] `director/cli.py`:`python -m director.cli --tracks ... --kp ... --video ... --out ...`
      串起 1→4。
- [ ] 用带球 MVP 标准素材跑通 → 肉眼检「跟随持球人」、持球人切换平滑、密集区不乱跳。
- [ ] 录一段 before/after 对照(全场固定 vs 导播跟随)。

## 解耦验收(AC-6)

- [ ] `grep -ri "torch\|ultralytics\|sam3\|courtstate" director/` → 必须空。
- [ ] 无 GPU 环境:`pytest` 全绿(`-m "not integration"`)。

## 收尾

- [ ] 覆盖率 ≥ 80%(`pytest --cov=director`)。
- [ ] ruff/black 通过。
- [ ] `trellis-check`(spec 合规 / 类型 / lint)。
- [ ] `trellis-update-spec`:沉淀「director 与 sam 的 jsonl 契约」到 sam 的 consumers spec。

## 风险与回退点

| 风险 | 触发条件 | 回退 |
|------|----------|------|
| 球轨迹平滑仍不稳 | ball_smoother 单测过但真素材持球人乱跳 | 放大 Kalman 预测窗口 N,或持球人投票窗口加长 |
| sam 重跑后球仍 recall 极低 | 带球素材里球框稀疏 | MVP 临时退 D3 纯质心兜底(已知降级),记 issue 不阻塞 |
| OpenCV 渲染太慢 | 4K 逐帧裁剪耗时超预期 | 提前换 ffmpeg crop+scale 管线(阶段1本就要做) |
| PIP homography 抖 | kp_h 某些帧 H 不稳 | PIP 用滑窗中值 H 平滑,或默认关 PIP |

## 风险文件 / 不可碰

- `basketball-sam/` 全仓:**只读不改**(director 是独立仓库,通过文件契约消费)。
  若 D5 重跑素材需要改 sam 脚本参数,在 sam 仓库另开任务,不在本任务动 sam 代码。
