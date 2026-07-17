# Design

## Stable Contracts

- Sample：RGB/mask/bbox/keypoints/parts/visibility/quality/source tracklet。
- Prototype：global embedding、part embeddings、used frames、quality weights。
- Evidence edge：appearance、parts、number、attributes、team、court、motion、margin、decision。
- Decision：`confirmed/uncertain/different`，必须带原因。

## Data Flow

`detections/tracklets` → quality gate → clean samples → global/part/KPR embeddings → tracklet prototype → evidence fusion → conservative association → QA/overlay。

## Safety Boundaries

- 多人框、严重遮挡、bad bbox 不更新 appearance。
- SAM/pose/KPR 输出是观测，不是身份 GT。
- 号码和属性是软证据；球队冲突是硬拒绝。
- 模型不可用时回退现有 uncertain-safe association。

## Artifacts

- 代码、配置、指标 JSON 入 Git。
- 视频、crops、masks、embeddings、weights 留在 `198:/home/d0ng/basketball-artifacts/`。
- 本机交付放 `~/Movies/basketball-sam/`。
