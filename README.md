# basketball-sam

**Open basketball video understanding for broadcast / fixed-camera games.**

从单路 CBA/篮球转播或固定广角录像中，产出可复现的：

- 球员检测与分镜内追踪（tracklets）
- 球场单应性（court homography）与场上坐标
- 队别 / 号码等身份证据（fail-closed，不确定则 `unknown`）
- 供下游虚拟导播与战术分析使用的结构化中间产物（如 `tracks.jsonl`）

> Status: active research / production-pipeline prototype.  
> Maintainer: sole primary maintainer.

---

## Why this project

商用体育分析管线昂贵且封闭。`basketball-sam` 把「检测 → 分镜追踪 → 球场标定 → 身份证据 → 人工 QA」拆成可测试、可版本化的开源模块，强调：

1. **零错优先于高覆盖** — 证据不足不自动认人  
2. **可复现** — 关键路径可单测、可字节级复跑  
3. **契约稳定** — 与下游 `basketball-director` 通过文件契约解耦，不反向 import  
4. **评测驱动** — HOTA / identity purity / owner review gold，而不是观感调参

---

## Pipeline (high level)

```text
broadcast / fixed-cam video
  → shot detection
  → player detection (e.g. RF-DETR family)
  → per-shot anonymous tracking
  → court homography (anchor-flow, fail-closed)
  → number / team / role evidence (conservative)
  → uncertain queue + human QA
  → tracks.jsonl / court coords
       ↓
  basketball-director (virtual broadcast crop)  [separate repo]
```

当前公开重点模块：

| Area | Location | Notes |
|------|----------|--------|
| Court calibration | `courtstate/experiments/court_calib/` | anchor-flow v46：锚链 + 光流填充，几何门控 |
| Tracking / track atoms | `courtstate/experiments/hota_eval/` | 评测、切分/连接候选、identity benchmarks |
| Consumers / IO | `courtstate/consumers/` | tracks 写出、overlay、court helpers |
| Plans & research | `docs/` | 路线图、先验调研、阶段复盘 |
| Engineering discipline | `.trellis/` | task / spec / workflow（项目内工程框架） |

---

## Design principles

- **Fail-closed identity**: prefer `unknown` / `pending` over wrong merge  
- **No silent CPU fallback** on GPU jobs  
- **Versioned artifacts**: never overwrite published `outputs/*-vN`  
- **Gold isolation**: review labels are for scoring after inference, not baked into logic  
- **Weights & raw media stay out of git**

---

## Repository layout

```text
basketball-sam/
├── courtstate/
│   ├── consumers/          # production-facing helpers & IO
│   └── experiments/        # court_calib, hota_eval, jersey_number, ...
├── docs/                   # plans, research, devops notes
├── scripts/                # local sync / review helpers
├── .trellis/               # tasks, specs, workflow
├── AGENTS.md               # agent/contributor entry
└── README.md
```

Large files are intentionally ignored:

- model weights (`*.pt`, `*.pth`, `*.onnx`, `*.ckpt`, …)
- videos (`*.mp4`, `*.mov`, …)
- run outputs (`outputs/`, `*.jsonl`, `frames/`)

---

## Quick start (developers)

> 本仓库是研究型代码库，依赖与远端 GPU 环境因实验阶段而异；请先读 `docs/` 与对应子目录说明，再跑具体脚本。

```bash
git clone https://github.com/windoll7777-beep/basketball-sam.git
cd basketball-sam

# recommended: project venv
python3 -m venv .venv
source .venv/bin/activate
# install the deps required by the module you are running
# (court calib / tracking / eval stacks differ)

# example: local pure-function tests for court calib (no GPU)
python -m pytest courtstate/experiments/court_calib/test_anchor_flow_court.py -q
```

### Data & weights

- Place videos and checkpoints **outside** git (or only locally; gitignored).  
- Do **not** commit CBA raw broadcasts, private Gold labels, or third-party checkpoints.  
- Public contributions should use synthetic clips, self-recorded footage you own, or datasets with clear licenses.

---

## Downstream

[basketball-director](../basketball-director)（本地姊妹项目）消费本仓库导出的 `tracks.jsonl` / court 产物，做软件虚拟导播裁剪。两者文件解耦，便于单独复用。

---

## Roadmap (honest)

**Done / solidifying**

- Per-shot tracking contracts and evaluation harnesses  
- Court anchor-flow calibration with geometric gates + optical-flow fill  
- Conservative number/team evidence candidates and identity purity benchmarks  
- Extensive task research under `.trellis/` and `docs/`

**Not done / not claimed**

- Fully automatic cross-game named identity at production accuracy  
- Referee/staff auto labeling you can trust blindly  
- One-click install for every experiment path  

---

## Contributing

1. Read `AGENTS.md` and the relevant `.trellis/spec/` notes before large changes.  
2. Prefer small PRs with tests and a short repro.  
3. Keep uncertain identity paths fail-closed.  
4. Do not add secrets, private media, or weights.

Issues and PRs welcome once the public remote is live.

---

## License

MIT — see [LICENSE](./LICENSE).

---

## Maintainer

- GitHub: [@windoll7777-beep](https://github.com/windoll7777-beep)
- Role: primary maintainer (architecture, experiments, evaluation, releases)

If you work on basketball CV, broadcast analytics, or multi-object tracking under heavy occlusion, stars and issue reports help prioritize the public roadmap.
