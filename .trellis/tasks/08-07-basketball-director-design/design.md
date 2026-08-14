# design.md — basketball-director 阶段 0 MVP

> 对应 `prd.md` 的 D1–D7 / R1–R6 / AC1–AC6。本文档只设计阶段 0(后处理虚拟导播),
> 但架构为阶段 1(实时)留出流式化口子(见 D4)。

## 架构总览:管道模式(D7)

四个纯函数式阶段,每阶段输入/输出为 frozen dataclass,中间产物可落盘 jsonl。
调参时只重跑下游阶段。

```
tracks.jsonl ─┐
              ├─[1 ball_smoother]────→ smoothed_balls (jsonl)
kp_h.jsonl ───┤
              ├─[2 possession_resolver]→ possession (jsonl, 每帧持球人 obj_id)
              ├─[3 director]──────────→ shot_list (jsonl, 每帧镜头锚点+窗口)
原视频 ───────┴─[4 renderer]──────────→ director.mp4 (1080p/16:9, PIP 可选)
```

## 目录结构(独立仓库 `/Users/zhangwendong/basketball-director`)

```
basketball-director/
├── README.md
├── pyproject.toml              # 纯 Python + opencv-python + numpy + pillow;无 torch
├── .trellis/                   # 接入 Trellis(Open Question 2)
├── director/
│   ├── __init__.py
│   ├── io.py                   # 读 tracks.jsonl / kp_h.jsonl;写中间 jsonl
│   ├── models.py               # frozen dataclass 契约(见下)
│   ├── ball_smoother.py        # R1 / 阶段1
│   ├── possession_resolver.py  # R2 / 阶段2
│   ├── director.py             # R3 / 阶段3(导播决策)
│   ├── renderer.py             # R4 / 阶段4(裁剪+PIP)
│   └── cli.py                  # argparse 串管道,各阶段可单独跑
└── tests/
    ├── test_ball_smoother.py        # AC-1(合成数据)
    ├── test_possession_resolver.py  # AC-2
    ├── test_director.py             # AC-3
    ├── test_renderer.py             # AC-4(合成帧,不依赖真视频)
    └── fixtures/                    # 合成 tracks/kp_h/小球状 mp4
```

## 数据契约(frozen dataclass)

```python
# models.py
@dataclass(frozen=True)
class SmoothedBall:
    frame_idx: int
    cx: float | None          # None = 该帧确无球(平滑后仍丢)
    cy: float | None
    confidence: float         # 平滑来源的置信度

@dataclass(frozen=True)
class Possession:
    frame_idx: int
    ball_handler_id: int | None   # 持球人 obj_id;None=退质心
    fallback: str                 # "handler" | "centroid"

@dataclass(frozen=True)
class Shot:
    frame_idx: int
    cx: float                  # 镜头中心(源4K像素坐标)
    cy: float
    zoom: float                # 变焦倍数(D6: 1.5~3,默认2)
    show_pip: bool             # 是否画全场小地图
```

## 各模块设计

### 阶段1 `ball_smoother`(R1, AC-1)

- 输入:逐帧球框(从 tracks.jsonl 过滤 `cls in BALL_ALIASES`,无 ID)。
- 算法:轻量 Kalman(恒速模型)+ 缺帧短期预测(≤ N 帧,N≈15);单帧飞点用速度一致性剔除。
- 输出:`SmoothedBall` 序列;球丢失 > N 帧时输出 `cx=cy=None`(诚实丢球,不瞎补)。
- 单测(AC-1,合成数据,不依赖 sam/视频):「球丢失 N 帧仍连续」「飞点被剔除」「长丢不补」。

### 阶段2 `possession_resolver`(R2, AC-2)

- 输入:`SmoothedBall` + 球员 tracks(过滤 `cls=player`)。
- 算法:平滑球点到球员框 IoU/距离最近者;时序投票(滑动窗口多数票)锁定 `obj_id`,
  球短暂丢失时保持上一帧持球人(连续性)。
- 输出:`Possession` 序列;球长丢且投票无主 → `ball_handler_id=None`(触发下游降级)。

### 阶段3 `director`(R3, AC-3)

- 输入:`Possession` + 球员 tracks + `SmoothedBall` + `kp_h.jsonl`(进攻方向)。
- 决策(每帧产 `Shot`):
  - 主锚点:`Possession.ball_handler_id` 的中心;叠加球位置加权(D1)。
  - 窗口(D3 自适应):持球人靠边 → 偏移;球速高 → 拉广(降 zoom);阵地战 → 收紧。
  - 降级(AC-3):`ball_handler_id=None` → 退全体球员质心;窗口同时拉广(广角兜底)。
  - 平滑:锚点用低通滤波(EWMA)消除抖动,避免帧间跳变。

### 阶段4 `renderer`(R4, AC-4)

- 输入:`Shot` 序列 + 原视频。
- 渲染:按 `Shot.cx/cy/zoom` 从 4K 源裁窗 → resize 到 1080p;`show_pip=True` 时
  右下角叠全场俯视缩略图(homography 投影球员/球点)。
- 实现:ffmpeg 滤镜(.crop + .scale)或 OpenCV;MVP 用 OpenCV 逐帧(简单、可调),
  阶段 1 实时化再换 ffmpeg 管线。
- 单测(AC-4):合成小视频 + 合成 Shot → 验证输出分辨率/画幅/PIP 开关。

## 解耦边界(AC-6 / R5)

- director 仓库 `pyproject.toml` **不出现 torch / ultralytics / sam**。
- 所有 sam 输出经文件契约进入;CI 在无 GPU 环境只跑单测(合成 fixtures)。

## 阶段 1(实时)的预留口子(不实现,只设计)

- 各阶段输入/输出契约不变;`io.py` 增加「流式读 jsonl 尾部」模式。
- renderer 阶段 1 换 ffmpeg 推流管线(本任务不做)。

## Trade-offs 记录

- 球平滑用 Kalman 而非纯最近邻:D2 已定,换来持球人连续性,代价是多一个状态量(可接受)。
- renderer 用 OpenCV 而非 ffmpeg:MVP 求简单可调;阶段 1 再换,届时 `renderer.py` 内部重写、契约不变。
- PIP 默认开:D6 已定,密集区降迷失感;性能开销小(只画点)。
