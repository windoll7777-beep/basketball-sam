# 自动追踪录像篮球比赛系统设计(basketball-director)

## Goal

把一台固定 4K 广角相机录下的全场篮球比赛,自动变成一版「像样导播」的跟随视频——
无需人工操作摄像机,无需机械云台。对标 Veo 的「软件虚拟导播」路线。

`basketball-director` 是独立仓库,把 `basketball-sam` 作为**分析后端依赖**复用,
自己只做 sam 完全缺失的三件事:**导播决策 + 画面裁剪渲染 + 录像编排**。

## Background

### 开源现状

「自动追踪录像篮球比赛」赛道被商业产品(Veo / Pixellot / Sony PTZ auto-framing / BallerCam)垄断,
**开源无开箱即用完整系统**。可复用的只有「零件」:roboflow/sports(检测+追踪+聚类,足球为主)、
PyImageSearch 球追踪、Zack Akil 自动体育录像原型。相机控制层(PTZ/ONVIF)与「导播决策」
层在开源世界几乎空白——后者是 director 的原创价值点。

### basketball-sam 的对外契约(director 消费的接口,代码取证)

`TrackRecord`(`courtstate/consumers/tracks_writer.py:8`)逐帧逐对象写入 `tracks.jsonl`:

| 字段 | 含义 |
|------|------|
| `frame_idx` / `obj_id` / `cls` | 帧号 / 轨迹 ID(稳定) / 类别名 |
| `x1,y1,x2,y2` / `score` | 像素框 / 检测置信度 |
| `cx,cy,area` | 派生:中心点 / 面积 |

类别体系(`courtstate/consumers/rfdetr_botsort_run.py:48`):
```
{0: basketball, 1: net, 2: player, 3: referee}
TRACKED_CLASSES = {"player","referee","net"}   # 进 tracker,有稳定 obj_id
BALL_ALIASES    = {"basketball", ...}           # 逐帧 passthrough,无轨迹 ID
```

**关键约束(已直接塑造下面的需求):**
- 球**无轨迹 ID** + 小目标 recall 偏低(`experiments/sliding_window/` 在攻) → 导播不能纯跟球,必须先做球轨迹平滑。
- 无「持球人」概念 → director 必须自己推断。
- 球场坐标系:`court_keypoint_calib.py` 在 consumers 稳定层,`project(H,x,y)` 像素→球场坐标;
  且**已能产出 per-frame H 的 `kp_h.jsonl`**(环境变量 `KP_OUT`,`{frame_idx, H:9个数}`,见 `court_keypoint_calib.py:80`)。

### basketball-sam 的缺口(= director 职责边界,全仓 grep 确认)

无相机/云台控制(`ptz`/`onvif`/`rtsp`/`servo` 均无);无导播决策;无实时流接入;
无视频裁剪渲染。

## Resolved Decisions(已定,逐问逐答得出)

- **D1 导播主锚点 = 持球人为主 + 球位置加权**;持球人识别失败时退到全体球员质心(动作重心)兜底。
  不纯跟球(无 ID + recall 低,镜头会乱);不纯跟持球人(传球瞬间跳变)。
  球作为持球人位置的修正权重,使锚点平滑;持球人丢失时退质心,永不丢画面。
- **D2 持球人推断 = 策略 B**:先给无 ID 的球做轻量轨迹平滑(Kalman/最近邻),
  再用「平滑球点 ↔ 最近球员框」+ 时序投票锁定持球人 `obj_id`。
  球轨迹平滑器是阶段 0 的**第一个核心模块**,阶段 1 实时化直接复用;
  时序投票让球短暂丢失时「记住」上一帧持球人,避免乱切 ID。
- **D3 镜头窗口 = 自适应跟随 + 后期情境**:MVP 做自适应跟随窗口
  (持球人位置 + 球速 → 自适应缩放/偏移);情境识别(快攻切广角、死球/罚球切固定构图)
  作为阶段 0 收尾增强,不阻塞 MVP。
- **D4 与 sam 的依赖 = 文件解耦**(代码取证确认 sam 已就绪,零侵入):
  director 只读 `tracks.jsonl` + `kp_h.jsonl`,**不 import sam、不需 torch/GPU/SAM3**。
  阶段 0 可完全脱离 GPU 用已有 jsonl 离线开发;阶段 1 改流式读,架构不推倒。
  → director 仓库 = 纯 Python + ffmpeg/PIL,部署到球场普通电脑即可。
- **D5 MVP 素材 = 重跑带球 tracks.jsonl**(取证发现缺口):
  现成 `outputs/test11-anchor-safe-v1/tracks.jsonl`(251 帧,2240 条)**全是 player,无 basketball 类**。
  D1/D2 强依赖球 → **必须用 sam 重跑一段 clip、开启 ball 类别**产带球 tracks.jsonl 作 MVP 标准素材。
  纯算法模块(ball smoother)用合成数据先写单测,不阻塞。无现成 `kp_h.jsonl`,需对所选 clip 跑一次 calib。
- **D6 输出画幅**:16:9 / 1080p 为主(通用,不丢横向运动);变焦倍数可配(1.5×~3×,默认 2×);
  全场 PIP 小地图可开关(默认开,用 homography 投影点画俯视缩略图,对标 Veo)。
  9:16 竖屏作为渲染参数可选,MVP 不做。

## Requirements(阶段 0 MVP)

- **R1 球轨迹平滑器**(`ball_smoother`):吃逐帧球框(带噪声/缺帧),吐平滑连续球点。
- **R2 持球人推断**(`possession_resolver`):平滑球点 + 球员 tracks → 每帧持球人 `obj_id`,球丢失有连续性。
- **R3 导播决策**(`director`):每帧输出镜头锚点 + 窗口(中心/缩放/偏移);持球人丢失退球员质心。
- **R4 渲染导出**(`renderer`):`tracks.jsonl` + `kp_h.jsonl` + 原视频 → 1080p/16:9 mp4;变焦可配;PIP 可开关。
- **R5 解耦**:director 无 torch/sam import,纯 Python + ffmpeg/PIL;无 GPU 环境可跑全部单测。
- **R6 MVP 标准素材**:用 sam 重跑一段 clip 产带球 `tracks.jsonl` + 对应 `kp_h.jsonl`。

## Acceptance Criteria(阶段 0 MVP)

- [ ] **AC-1 球平滑器**:合成数据单测覆盖「球丢失 N 帧仍连续」「单帧飞点被剔除」。
- [ ] **AC-2 持球人**:球短暂丢失时持球人不乱切(连续性测试)。
- [ ] **AC-3 导播决策**:持球人丢失时优雅退到球员质心(降级测试)。
- [ ] **AC-4 渲染**:输出 1080p/16:9 mp4;变焦倍数可配;PIP 可开关。
- [ ] **AC-5 端到端**:带球 MVP 标准素材跑通 → 「跟随持球人」视频,持球人切换平滑、密集区不乱跳。
- [ ] **AC-6 解耦**:无 GPU 环境 CI 跑通全部单测。

## Phasing(分阶段路线图)

- **阶段 0(本任务)= 后处理虚拟导播 MVP**。R1–R6 + AC1–AC6。
- **阶段 1 = 实时直播版**:sam 实时产 jsonl → director 流式读 + ffmpeg 实时裁剪推流。
  关键卡点:实时 4K 检测的延迟与吞吐。
- **阶段 2(可选)= 增强**:叠加 PTZ 物理特写机位 / 多机位切换导播。

## Out of Scope(本任务)

- 物理 PTZ 云台驱动(阶段 2)。
- 多机位同步与切换(阶段 2)。
- 不重做检测/追踪/号码识别——直接用 sam 结果。
- 实时直播管线(阶段 1,本任务只做架构铺垫,见 D4)。

## Open Questions

> 六个核心决策(D1–D6)已定。以下为实现前可澄清、但不阻塞 prd 收口的产品取向:

1. MVP 标准素材选哪个 clip?(test11 / test9 / 重新拍?——影响 D5 重跑;实现前可定)
2. 仓库是否现在就接 Trellis spec 体系?(独立新仓库的工程纪律——建议接,实现时定)
