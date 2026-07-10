# Build vs Buy — CBA 720P 单路转播视频球员追踪商业方案核验

- 日期：2026-07-10
- 场景：已有 CBA 单路 1280×720 转播视频文件，离线批处理，输出逐帧 player bbox + track_id + 球队 + 球场坐标
- 方法：仅公开资料（官网、官方文档、GitHub）。未联系任何供应商销售。
- 约束：区分场馆硬件方案 vs broadcast-feed 方案；营销中 "AI tracking" 不等于可导出生产级逐帧数据。

## 1. 结论先行（Stop）

**无 POC 候选。** 公开资料层面无任何商业方案能同时满足：

1. 接收已有 720P 单路 broadcast 文件；
2. 输出逐帧 player bbox + track_id + 球队 + 球场坐标的生产级 API；
3. 公开 API 文档、公开定价、可自助调用。

唯一在官网明确声称能从 broadcast 视频提取篮球 player tracking data 的是 **Stats Perform AutoStats**，但其无公开 API 文档、无定价、无中国/CBA 支持证据，且面向联盟级客户。其余候选要么依赖场馆硬件（PlaySight、Hudl Focus、SportVU 历史路线），要么只做视频切片/分析报告而非 per-frame tracking data（Synergy、Hudl Assist），要么不覆盖篮球（Sportlogiq）。

**建议**：自研路线（build）继续推进，buy 方向仅保留 Stats Perform AutoStats 作为"需授权后询价"候选，不阻塞主线。

## 2. 供应商能力矩阵

| 供应商 | 接收已有 broadcast 720P 文件？ | 需场馆硬件？ | 输出 per-frame tracking data？ | 公开 API/文档？ | 公开定价？ | 中国/CBA 支持 | 商业/开源 | 证据 |
|---|---|---|---|---|---|---|---|---|
| **Stats Perform AutoStats** | 声称可以（"remote video sources"） | 声称无需（"insight once required in-venue hardware"） | 声称有（player tracking data） | unknown（未见公开 API 文档） | unknown | unknown | 商业 SaaS | [statsperform.com/team-performance/basketball](https://www.statsperform.com/team-performance/basketball/) |
| **Genius Sports / Second Spectrum** | unknown（主推联盟级合作） | unknown（公开信息为联盟/转播合作，未见 raw-feed API） | unknown（产品为表演/博彩数据，非 per-frame export） | 无公开 tracking API | unknown | unknown（无公开证据） | 商业 SaaS | [geniussports.com](https://www.geniussports.com)、[secondspectrum.com](https://www.secondspectrum.com/)（现为登录页） |
| **Hudl（含 Synergy/Assist）** | 部分（接受上传视频做 breakdown） | Hudl Focus 需场馆装摄像头 | 否（输出视频切片 + 标注报告，非 per-frame 坐标） | 否 | unknown | unknown | 商业 SaaS | [hudl.com/basketball](https://hudl.com/basketball) |
| **PlaySight** | 否（依赖 SmartCourt 摄像头） | 是（PS PRO / PS GO 固定安装） | 未知（主推自动转播 + 直播） | 否 | unknown | unknown | 商业 SaaS（场馆硬件） | [playsight.com](https://playsight.com) |
| **Sportlogiq** | 是（CV 追踪 broadcast feed） | 否 | 是（API 提供 player location + movement + speed + distance） | 是（声称有 API，未见公开文档） | unknown | unknown | 商业（Teamworks 收购） | [sportlogiq.com/technology](https://www.sportlogiq.com/technology/) |
| **BallerTV** | 否（youth 赛事直播平台） | 是（赛事现场转播） | 否 | 否 | N/A | 否 | 商业平台 | [ballertv.com](https://www.ballertv.com) |
| **TrackLab**（开源框架） | N/A（自研框架，非服务） | N/A | N/A（需自建管线） | N/A | 免费 | N/A | MIT 开源（见 design.md 第 6 节） | design.md 标注 MIT |
| **SoccerNet**（开源参考） | N/A（数据集 + 挑战） | N/A | N/A（学术数据集，sn-jersey 做号码识别） | N/A | 免费 | N/A | SoccerNet 数据 CC BY-NC；sn-jersey 代码 Apache | [github.com/SoccerNet/sn-jersey](https://github.com/SoccerNet/sn-jersey) |

### 分类说明

**联盟/场馆级替代（不能替代 raw-video 管线）**：
- PlaySight — 必须在场馆装 SmartCourt 多机位摄像头
- Hudl Focus Indoor — 需在球馆固定安装摄像头（与 PlaySight 同类）
- 历史上 SportVU（Stats Perform 旧产品）也靠场馆顶部摄像头，已被 AutoStats 的 broadcast-feed 路线取代

**broadcast-feed 处理（理论上能接收已有文件）**：
- Stats Perform AutoStats — 唯一明确声称从 broadcast video 提取篮球 tracking data 的商业方案
- Sportlogiq — 技术路径匹配（CV + broadcast feed + API），但不覆盖篮球

**视频分析报告（非 tracking data）**：
- Hudl Assist / Synergy / Instat — 输出标注好的视频片段和统计报告，不输出 per-frame x/y 坐标
- Hudl Sportscode — 手动/半自动视频标签工具，需人工操作

## 3. 候选深度评估

### 3.1 Stats Perform AutoStats — 唯一接近候选，但不达 POC 门槛

**证据（官网原文）**：
- "AI captures value basketball tracking data optimal way provide objective dynamic analysis through broadcast video"
- "AutoStats collects comprehensive tracking data any basketball game through remote video sources, vastly expanding data available collected performance analysis truly scalable scouting efforts"
- "insight once required in-venue hardware"（暗示无需场馆硬件）

**未决项（需授权后询价）**：
1. API 是否可导出逐帧 player bbox + track_id + 球队分类 + 球场坐标？还是只有聚合统计？
2. 输入是否接受任意 720P broadcast 文件？还是仅限其合作赛事源？
3. 定价模型（订阅 vs 按场 vs 按分钟视频）？
4. 数据归属：客户是否拥有原始 tracking data？能否用于模型训练？
5. 中国部署 / CBA 版权授权？
6. 延迟：离线批处理 turnaround 时间？
7. 最小合作门槛（是否只接联盟级合同）？

**判断**：技术方向最匹配，但公开信息不足以判断是否对单项目可购买。归 "unknown + 需询价"，不作为阻塞主线候选。

### 3.2 Genius Sports / Second Spectrum — 无公开 API 证据

Second Spectrum 已并入 Genius Sports。secondspectrum.com 现仅为 Performance Studio 登录页（需账户）。公开层面只有联盟/转播商合作（NBA、EPL），未见面向单项目的 per-frame tracking data API 或文件导出产品。

Genius Sports 主站产品线：Perform / Engage / Bet / GeniusIQ / Data Capture / Sports Data API。"Data Capture" 和 "Sports Data API" 页面多次 500/404，无法确认是否提供篮球 broadcast-feed tracking（而非博彩用的赛事级数据）。

**判断**：归 "unknown + 联盟级，无证据支持单项目采购"。

### 3.3 Hudl / Synergy — 场馆硬件或视频报告，非 tracking data

- **Hudl Focus Indoor**：需在球馆 24/7 固定安装摄像头，自动拍摄 + 上传。属于场馆硬件路线，不能处理已有 broadcast 文件。
- **Hudl Assist / Synergy / Instat**：接受视频做 breakdown，但输出是标注好的视频片段 + 报告，不是逐帧坐标数据。
- **Hudl Sportscode**：视频标签工具，需教练/分析师手动操作。

**判断**：不能替代 raw-video tracking 管线。

### 3.4 PlaySight — 场馆硬件，明确排除

SmartCourt 产品线（PS PRO / PS PRO+ 4K/8K / PS GO）均需场馆安装。主要运动为网球/pickleball/padel/squash/乒乓球。篮球不是重点运动。主推自动转播 + 直播，非 tracking data API。

**判断**：归 "联盟/场馆级替代"，不当 raw-video API。

### 3.5 Sportlogiq — 技术匹配但不覆盖篮球

技术路径最接近自研方向：CV 追踪 broadcast feed、API 输出 player location + speed + distance + heatmap、近实时、被 Teamworks 收购。但运动覆盖仅 hockey/soccer/football/youth sports，**无篮球产品线**。

**判断**：作为开源/技术参考无意义（闭源），作为篮球候选排除。可关注其技术博客了解 CV 追踪 broadcast 的工程经验。

## 4. 12 个月 TCO 模板（build / buy / hybrid）

> 所有金额为估算占位，`unknown` 表示公开资料无法确认。单位：人民币元（¥）。Buy 侧因无公开定价，全部 unknown。

### 4.1 Build（自研，本项目当前路线）

| 项 | 月 | 12 个月 | 备注 |
|---|---|---|---|
| 人力（1.5 FTE 算法 + 工程） | ¥120,000 | ¥1,440,000 | 含 RF-DETR / MOT / 关联 / QA |
| GPU（A100/4090 云或本地） | ¥8,000 | ¥96,000 | 推理 + 训练 |
| 数据标注（CBA 赛事样本） | — | ¥80,000 | 一次性，shot/player/jersey |
| 存储 + 基建 | ¥1,500 | ¥18,000 | 对象存储 + CI |
| 许可证法务（BoxMOT AGPL 等） | — | ¥20,000 | 一次性评估 |
| **合计** | | **¥1,654,000** | |

### 4.2 Buy（假设采购 Stats Perform AutoStats 类方案）

| 项 | 月 | 12 个月 | 备注 |
|---|---|---|---|
| 订阅 / 按场费 | unknown | unknown | 无公开定价，联盟级合同可能年百万级 |
| 一次性集成 | unknown | unknown | 需询价 |
| 人力（对接 + 数据处理） | ¥20,000 | ¥240,000 | 大幅低于 build |
| **合计** | | **unknown（≥ ¥240,000 + 采购费）** | |

**风险**：无法确认是否对单项目开放；数据归属和训练使用权未知；CBA 版权授权未知。

### 4.3 Hybrid（自研主线 + 采购校准数据）

| 项 | 12 个月 | 备注 |
|---|---|---|
| 自研主线（同 4.1） | ¥1,654,000 | |
| 采购 1-2 场 CBA ground truth 标注数据 | ¥30,000 | 一次性，用于校准 |
| 采购商用数据源做对比基准 | unknown | 可选 |
| **合计** | **≈ ¥1,684,000** | 增量小，风险低 |

## 5. 值得询价的候选（需用户授权后联系，当前不发送）

**候选 A：Stats Perform AutoStats**
- 理由：唯一公开声称从 broadcast 视频提取篮球 tracking data 的商业方案
- 风险：可能只接联盟级合同；无公开 API/定价

**候选 B：Genius Sports（确认 Second Spectrum / Data Capture 产品）**
- 理由：NBA/EPL 合作经验，技术能力强
- 风险：主推联盟/博彩客户，未见单项目 tracking API

> 无更多候选。PlaySight、Hudl Focus、SportVU 依赖场馆硬件；Hudl Assist/Synergy 只出报告不出 tracking data；Sportlogiq 不覆盖篮球；BallerTV 是直播平台。

## 6. 供应商问卷草稿（15 题，不发送）

**致 Stats Perform / Genius Sports 供应商：**

1. 能否接收客户提供的单路 720P（1280×720）篮球转播视频文件（mp4）做离线批处理？
2. 是否需要客户安装任何场馆硬件（摄像头、传感器）？
3. 输出是否包含逐帧（per-frame）player bounding box（x1,y1,x2,y2）？
4. 输出是否包含每个 player 的持久 track_id（跨镜头保持身份）？
5. 输出是否包含球队分类（主/客队）？
6. 输出是否包含球场坐标（court_x, court_y，单应性映射后）？
7. 是否包含篮球（ball）的逐帧位置？
8. 数据交付方式：API（REST/流式）、文件导出（JSON/CSV/Parquet）、还是 SaaS 看板？请给 schema 样例。
9. 典型 turnaround 时间：离线处理一场 2 小时比赛需要多久？
10. 定价模型：年订阅、按场、按分钟视频、还是按数据量？最小合同门槛？
11. 客户是否拥有输出的原始 tracking data？能否用于内部模型训练？
12. 是否有中国境内部署或合作伙伴？是否处理过 CBA 或中国篮球赛事？
13. 模型是否在客户视频上微调？训练数据是否可用于客户专属模型？
14. 输出质量保证：是否提供置信度、QA 队列、人工复核接口？
15. 可否提供 1 场比赛的免费 POC（客户提供 720P 视频文件，贵方返回 tracking data）？

## 7. 未决项与下一步

| 未决项 | 解决方式 |
|---|---|
| Stats Perform AutoStats 是否对单项目开放 | 需用户授权后发问卷 |
| AutoStats 是否输出 per-frame + track_id + 球场坐标 | 同上 |
| Genius Sports Data Capture / Sports Data API 具体能力 | 页面多次 500，需授权后直接问销售 |
| 是否存在未进入公开搜索的国内供应商（CBA 数据合作伙伴） | 需用户确认是否有 CBA 官方数据合作方 |
| AutoStats / Genius 价格区间 | 需询价 |

**建议**：
1. 自研主线不阻塞，buy 结论为"无可用即采候选"。
2. 若用户有意向，授权后只联系 Stats Perform 一家发问卷，不做 RFP。
3. 若 Stats Perform 回复不开放或价格超自研成本，直接关闭 buy 分支。

---

## 附录：证据来源清单

| 来源 | URL | 用途 |
|---|---|---|
| Stats Perform 篮球页 | https://www.statsperform.com/team-performance/basketball/ | AutoStats broadcast-feed tracking 声称 |
| Stats Perform NCAA 页 | https://www.statsperform.com/ncaa-football-basketball/ | AutoStats college basketball 客户 |
| Genius Sports 主站 | https://www.geniussports.com | 产品线总览 |
| Second Spectrum | https://www.secondspectrum.com/ | 现为 Performance Studio 登录页 |
| Hudl 篮球 | https://hudl.com/basketball | Hudl Focus 场馆摄像头 + Assist 报告 |
| PlaySight | https://playsight.com | SmartCourt 场馆硬件 |
| Sportlogiq Technology | https://www.sportlogiq.com/technology/ | broadcast-feed CV 追踪 + API（无篮球） |
| BallerTV | https://www.ballertv.com | youth 直播平台，非 tracking |
| SoccerNet sn-jersey | https://github.com/SoccerNet/sn-jersey | 开源 jersey number 识别参考 |
| 本项目 design.md 第 6 节 | .trellis/tasks/07-10-cba-production-tracking-roadmap/design.md | TrackLab MIT / SoccerNet GSR GPL 许可证 |

## 变更记录

| 日期 | 变更 |
|---|---|
| 2026-07-10 | 初版，覆盖 8 个候选，结论：无 POC 候选，仅 Stats Perform 值得授权后询价 |
