"""Extract KPR embeddings with a fine-tuned backbone (CUDA-only).

与 extract_boundary_endpoint_kpr.py 同一链路,唯一差别:模型构建后加载
微调权重(state_dict,由 finetune manifest 绑定 sha256)。输入样本/pose 的
校验、crop+prompt、质量公式、manifest 结构全部复用,绑定链新增
finetune manifest → finetuned-weights.pt 的 checksum 核验。CUDA-only,
失败关闭不回退 CPU。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

import extract_boundary_endpoint_kpr as base
from detect_track_atom_boundaries import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--kpr-root", required=True, type=Path)
    parser.add_argument(
        "--config",
        default="configs/kpr/imagenet/kpr_occ_posetrack_test.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default="pretrained_models/kpr_occ_pt_IN_82.34_92.33_42323828.pth.tar",
    )
    parser.add_argument("--finetune-manifest", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    finetune_manifest_path = args.finetune_manifest.resolve()
    finetune_manifest = json.loads(finetune_manifest_path.read_text(encoding="utf-8"))
    weights_path = finetune_manifest_path.parent / "finetuned-weights.pt"
    expected = (finetune_manifest.get("outputs") or {}).get("finetuned-weights.pt")
    if not weights_path.is_file() or sha256_file(weights_path) != expected:
        raise ValueError("finetuned weights checksum mismatch")

    nvidia_smi = base.nvidia_smi_gate()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        import os

        os.environ[name] = str(args.cpu_threads)
    import os

    os.environ.setdefault("WANDB_MODE", "disabled")
    cv2.setNumThreads(args.cpu_threads)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU fallback is forbidden")
    torch.set_num_threads(args.cpu_threads)

    import os

    os.chdir(args.kpr_root.resolve())
    sys.path.insert(0, str(args.kpr_root.resolve()))
    import matplotlib
    import matplotlib.cm

    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
    from torchreid.scripts.builder import build_config
    from torchreid.tools.feature_extractor import KPRFeatureExtractor

    config = build_config(config_path=args.config)
    config.use_gpu = True
    extractor = KPRFeatureExtractor(config)
    model = extractor.model
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    state = torch.load(weights_path, map_location="cuda", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    dataset_path = args.dataset.resolve()
    samples = base.validate_samples(base.read_jsonl(args.samples.resolve()))
    poses = base.read_jsonl(args.pose.resolve())
    pose_by_key, poses_by_frame = base.pose_indexes(poses)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with torch.inference_mode():
        for start in range(0, len(samples), args.batch_size):
            batch = []
            metadata = []
            for sample in samples[start : start + args.batch_size]:
                request, details = base.crop_and_prompts(
                    dataset_path, sample, pose_by_key, poses_by_frame
                )
                batch.append(request)
                metadata.append(details)
            _, embeddings, visibility, _ = extractor(batch)
            embeddings_np = embeddings.detach().float().cpu().numpy()
            visibility_np = visibility.detach().float().cpu().numpy()
            records.extend(
                base.output_record(details, embedding, visible)
                for details, embedding, visible in zip(
                    metadata, embeddings_np, visibility_np, strict=True
                )
            )
            print(f"batch {start // args.batch_size + 1} written={len(records)}", flush=True)

    write_text = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    )
    output_path.write_text(write_text, encoding="utf-8")
    prompt_hits = sum(record["target_prompt_available"] for record in records)
    summary = {
        "samples": len(samples),
        "written": len(records),
        "target_prompt_available": prompt_hits,
        "target_prompt_missing": len(records) - prompt_hits,
    }
    manifest = {
        "schema_version": 1,
        "advisory_only": True,
        "training_allowed": True,
        "cpu_fallback_allowed": False,
        "backbone": "finetuned_kpr_basketball_contrastive",
        "inputs": {
            "samples": {
                "path": str(args.samples.resolve()),
                "sha256": sha256_file(args.samples.resolve()),
            },
            "pose": {
                "path": str(args.pose.resolve()),
                "sha256": sha256_file(args.pose.resolve()),
            },
            "config": {
                "path": str(args.kpr_root.resolve() / args.config),
                "sha256": sha256_file(args.kpr_root.resolve() / args.config),
            },
            "finetune_manifest": {
                "path": str(finetune_manifest_path),
                "sha256": sha256_file(finetune_manifest_path),
            },
            "checkpoint": {
                "path": str(weights_path),
                "sha256": sha256_file(weights_path),
            },
        },
        "parameters": {"batch_size": args.batch_size, "cpu_threads": args.cpu_threads},
        "runtime": {
            "nvidia_smi": nvidia_smi,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
        "summary": summary,
        "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
    }
    manifest_path = args.manifest.resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    manifest = run(parse_args())
    print(json.dumps(manifest["summary"], ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
