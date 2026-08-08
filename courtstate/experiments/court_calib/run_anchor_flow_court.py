"""CLI 入口：视频 → anchor-flow 逐帧 H + 画线渲染视频 + 诊断。

纯函数估计在 ``anchor_flow_court.py``；本脚本只做 IO + KaliCalib 检测 + 渲染。
本地无 GPU 跑不了（需 torch + KaliCalib 权重），在 bb198 远端跑；纯函数逻辑由
``test_anchor_flow_court.py`` 本地单测覆盖。

用法::

    run_anchor_flow_court.py --video PATH --output-dir DIR
        [--max-frames N] [--model PATH] [--kali-root DIR] [--device cuda]
        [--small-w 960] [--small-h 540] [--conf 0.5]

输出 ``output-dir``：
    court_H_anchor_flow.jsonl  逐帧 H + provenance（anchor_frame/h_source/inliers/...）
    lines.mp4                  画 FIBA 球场线的渲染视频
    diag.txt                   逐帧相邻位移（抖动诊断）
    manifest.json              参数 + advisory_only/test10_opened=false 快照

约束：test10 严格密封（不得传 test10 视频）；advisory_only=true；路径走 argparse。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _detect_with_kali(model, tf, dev: str, small: np.ndarray, conf: float) -> dict:
    import torch  # 远端依赖

    with torch.no_grad():
        hm = model(tf(small).to(dev).unsqueeze(0))
    out = hm[0].cpu().numpy()
    pix = np.swapaxes(out, 0, 2)
    pm = np.max(pix, axis=2, keepdims=True)
    pmap = np.swapaxes((pix == pm).astype(np.uint8), 0, 2)
    det: dict[int, tuple[float, float]] = {}
    for i in range(91):
        if float(out[i].max()) < conf:
            continue
        M = cv2.moments(pmap[i])
        if M["m00"] == 0:
            continue
        det[i] = (M["m10"] / M["m00"] * 4, M["m01"] / M["m00"] * 4)
    return det


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="anchor-flow court H estimator (render)")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=360)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--kali-root", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--small-w", type=int, default=960)
    ap.add_argument("--small-h", type=int, default=540)
    ap.add_argument("--conf", type=float, default=0.5)
    args = ap.parse_args(argv)

    # test10 密封守卫：显式拒绝。
    name = args.video.stem.lower()
    if "test10" in name or "test_10" in name:
        print("REFUSED: test10 sealed", file=sys.stderr)
        return 2

    if args.output_dir.exists():
        print(f"REFUSED: output-dir exists: {args.output_dir}", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True)

    # 远端重依赖：延迟导入，路径注入。
    sys.path.insert(0, str(args.kali_root))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "consumers"))
    import torch  # type: ignore
    import torchvision.transforms as T  # type: ignore
    from kalicalib.model_resnet import makeModel  # type: ignore
    from kali_court import draw_full_court, get_field_points  # type: ignore

    from anchor_flow_court import (
        AnchorFlowParams,
        corner_displacement,
        estimate_anchor_flow_homography,
    )

    template = get_field_points()
    model = makeModel().to(args.device)
    model.load_state_dict(torch.load(args.model, map_location=args.device))
    model.eval()
    tf = T.Compose(
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    cap = cv2.VideoCapture(str(args.video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    if frame_w <= 0 or frame_h <= 0:
        frame_w, frame_h = 1280, 720
    frames: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    dets: list[dict] = []
    for _ in range(args.max_frames):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        small = cv2.resize(f, (args.small_w, args.small_h))
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        dets.append(_detect_with_kali(model, tf, args.device, small, args.conf))
    cap.release()
    n = len(frames)
    print(f"read {n} frames", flush=True)

    params = AnchorFlowParams(template=template)
    result = estimate_anchor_flow_homography(grays, dets, params=params)
    print(
        f"status={result.status} anchor={result.anchor_frame} n={result.n_frames}",
        flush=True,
    )

    # court_H_anchor_flow.jsonl
    h_path = args.output_dir / "court_H_anchor_flow.jsonl"
    with h_path.open("w") as fh:
        for fr in result.frames:
            fh.write(
                json.dumps(
                    {
                        "frame_idx": fr.frame_idx,
                        "h_source": fr.h_source,
                        "inliers": fr.inliers,
                        "reprojection_err_px": (
                            None if fr.reprojection_err_px == float("inf")
                            else round(fr.reprojection_err_px, 3)
                        ),
                        "fused_beta": round(fr.fused_beta, 4),
                        "H": (None if fr.H is None else fr.H.tolist()),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 渲染 lines.mp4 + 诊断 diag.txt
    lines_path = args.output_dir / "lines.mp4"
    diag_path = args.output_dir / "diag.txt"
    vw = cv2.VideoWriter(
        str(lines_path),
        apiPreference=cv2.CAP_FFMPEG,
        fourcc=cv2.VideoWriter_fourcc(*"mp4v"),
        fps=fps,
        frameSize=(frame_w, frame_h),
    )
    disps: list[float] = []
    with diag_path.open("w") as dg:
        prev_H = None
        for i, f in enumerate(frames):
            small = cv2.resize(f, (args.small_w, args.small_h))
            H = result.frames[i].H
            if H is not None:
                small = draw_full_court(small, H, color=(0, 255, 0), thick=3)
            vw.write(
                cv2.resize(small, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
            )
            d = corner_displacement(H, prev_H, params.corner_pts_cm)
            if i > 0:
                disps.append(d)
            dg.write(f"f{i} disp={d:.1f}\n")
            prev_H = H
    vw.release()

    import statistics

    med = statistics.median(disps) if disps else 0.0
    p90 = sorted(disps)[int(len(disps) * 0.9)] if disps else 0.0
    mx = max(disps) if disps else 0.0
    print(
        f"disp median={med:.2f} p90={p90:.1f} max={mx:.1f} -> {lines_path}",
        flush=True,
    )

    # manifest.json（advisory / test10 密封 / 参数快照）
    sources = {}
    for fr in result.frames:
        sources[fr.h_source] = sources.get(fr.h_source, 0) + 1
    manifest = {
        "video": str(args.video),
        "max_frames": args.max_frames,
        "n_frames": n,
        "status": result.status,
        "anchor_frame": result.anchor_frame,
        "disp_median_px": round(med, 2),
        "disp_p90_px": round(p90, 1),
        "disp_max_px": round(mx, 1),
        "h_source_counts": sources,
        "params": result.params_snapshot,
        "advisory_only": True,
        "gold_eligible": False,
        "test10_opened": False,
        "competition": "CBA",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"DONE -> {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
