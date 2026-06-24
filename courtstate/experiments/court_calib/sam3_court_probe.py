"""Probe SAM3 with court-related prompts on a few frames.
Goal: find which text prompts yield useful court-line masks.
Output: per-prompt mask overlay PNG + coverage stats.
"""
import sys, time, shutil
from pathlib import Path
import numpy as np
import cv2
import torch
from sam3.model_builder import build_sam3_multiplex_video_predictor

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/autodl-tmp/cba_court/frames")
OUT = Path("/root/autodl-tmp/cba_court/court_probe")
OUT.mkdir(parents=True, exist_ok=True)
VIDEO_DIR = Path("/root/autodl-tmp/cba_court/_vdir")

PT_PATH = "/root/autodl-tmp/sam3_ckpt.pt"
BPE = "/root/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
TARGET_W, TARGET_H = 1280, 720

PROMPTS = [
    "basketball hoop",
    "rim",
    "backboard",
    "center circle",
    "the key",
    "paint",
    "restricted area",
    "free throw circle",
    "three point arc",
]


def to_array(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def masks_from_out(out):
    u = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    if "out_binary_masks" not in out:
        return u
    masks = to_array(out["out_binary_masks"])
    if masks.ndim != 3:
        return u
    obj_ids = to_array(out["out_obj_ids"]).reshape(-1) if "out_obj_ids" in out else np.arange(masks.shape[0])
    if masks.shape[0] != len(obj_ids) and masks.shape[-1] == len(obj_ids):
        masks = masks.transpose(2, 0, 1)
    for k in range(min(len(masks), len(obj_ids))):
        u = np.logical_or(u, (masks[k] > 0.5).astype(np.uint8)).astype(np.uint8)
    return u


print("loading...", flush=True)
predictor = build_sam3_multiplex_video_predictor(
    checkpoint_path=PT_PATH, bpe_path=BPE, use_fa3=False,
)
print("ready", flush=True)

# pick 3 diverse frames (different courts)
samples = [
    "r07_shanxi_gd/t0240.jpg",
    "r15_shanghai_sz/t0060.jpg",
    "r25_shenzhen_gd/t0060.jpg",
]
frames = [ROOT / s for s in samples]
bgrs = [cv2.imread(str(f)) for f in frames]
bgrs = [b for b in bgrs if b is not None]
H0, W0 = bgrs[0].shape[:2]

# write video dir
shutil.rmtree(VIDEO_DIR, ignore_errors=True)
VIDEO_DIR.mkdir(parents=True)
for i, fr in enumerate(bgrs):
    cv2.imwrite(str(VIDEO_DIR / f"{i:05d}.jpg"),
                cv2.resize(fr, (TARGET_W, TARGET_H)),
                [int(cv2.IMWRITE_JPEG_QUALITY), 85])

sess = predictor.handle_request(dict(
    type="start_session", resource_path=str(VIDEO_DIR),
    offload_video_to_cpu=True, offload_state_to_cpu=True,
))["session_id"]
predictor.handle_request(dict(type="reset_session", session_id=sess))

t0 = time.time()
for prompt in PROMPTS:
    print(f"\n=== {prompt} ===", flush=True)
    predictor.handle_request(dict(type="reset_session", session_id=sess))
    resp = predictor.handle_request(dict(type="add_prompt", session_id=sess,
                                          frame_index=0, text=prompt))
    outm = {0: masks_from_out(resp["outputs"])}
    for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sess)):
        outm[r["frame_index"]] = masks_from_out(r["outputs"])
    for i, u in enumerate(outm.values()):
        if i >= len(bgrs):
            break
        bgr = bgrs[i]
        h, w = bgr.shape[:2]
        u_full = cv2.resize(u, (w, h), interpolation=cv2.INTER_NEAREST)
        cov = float(u_full.mean() / 255.0)
        ov = bgr.copy()
        ov[u_full > 0] = (0, 0, 255)
        tag = samples[i].replace("/", "_").replace(".jpg", "")
        safe_p = prompt.replace(" ", "_")[:32]
        cv2.imwrite(str(OUT / f"{tag}__{safe_p}.jpg"), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        print(f"  {samples[i]}: cov={cov:.4f}  {time.time()-t0:.1f}s", flush=True)
    torch.cuda.empty_cache()

predictor.handle_request(dict(type="close_session", session_id=sess))
print(f"\nDONE -> {OUT}", flush=True)
