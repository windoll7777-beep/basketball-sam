# experiments/

从旧会话（361e5673）抢救的实验脚本。原在 `/tmp`（重启即失），搬入此处纳入版本控制。
均为 SAM3 管线的探索性代码，非生产。新 RF-DETR+ByteTrack 管线参考其 tracks.jsonl 接口。

## sliding_window/
SAM3 视频追踪迭代链 v2→v8。`patch_sw_v8.py` 为最终版。
- 输出 tracks.jsonl: `{frame_idx, obj_id, x1,y1,x2,y2, cx,cy, area}`（新管线须对齐此 schema）
- sliding-window = 帧目录 + session reset + propagate_in_video，控 VRAM
- `patch_sw_batch.sh` / `patch_sw_batch.py` 批量跑

## court_calib/
球场单应性 / 关键点校准。战术分析地基（像素坐标 → 2D 球场）。
- `kali_infer*.py` / `kali_visualize.py`: KaliCalib 单应性推理
- `cba_*.py`: CBA 数据集抽取/审核/伪标注选择
- `court_with_mask.py`, `test_court_v2.py`, `sam3_court_probe.py`: 球场线/掩码探测
- `cba_court_smoketest.py`, `cba_visual_audit.py`: 冒烟/视觉核查

## sam3_inference/
SAM3 推理与远程部署。
- `sam3_mask.py` (21 次编辑，核心), `sam3_perframe.py`: 逐帧/掩码推理
- `sam3_deploy.sh`: 上传到远程 GPU 主机 (autodl / 192.168.x)

## team_clustering/
球队识别与可视化。
- `make_red_sheet.py` / `make_full_sheet.py`: 球员裁剪接触图
- `render_team_video.py`: 叠加队伍色的输出视频
