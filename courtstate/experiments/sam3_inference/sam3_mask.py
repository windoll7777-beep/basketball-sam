"""SAM3 person-mask via video predictor. Patch torchvision.to_tensor to dodge
torch.from_numpy ABI break (torch C-ext rejects PIL-derived ndarray in this env).
torch.frombuffer takes raw bytes, bypassing the numpy type check.
"""
import sys, time, shutil
from pathlib import Path
import numpy as np
import cv2
import torch
import PIL.Image as _PIL

# Patch to_tensor BEFORE importing sam3 (it imports torchvision lazily).
import torchvision.transforms.functional as _TF
import torchvision.transforms.v2.functional as _TFv2

def _safe_to_tensor(pic):
    # Produce a contiguous uint8 HWC numpy buffer, then frombuffer -> CHW float.
    if isinstance(pic, _PIL.Image):
        mode = pic.mode
        n_ch = 1 if mode == "L" else len(mode)
        buf = pic.tobytes()  # raw bytes, not ndarray
        h, w = pic.size[1], pic.size[0]
        t = torch.frombuffer(buf, dtype=torch.uint8).reshape(h, w, n_ch)
    else:
        arr = np.ascontiguousarray(np.asarray(pic), dtype=np.uint8)
        t = torch.frombuffer(arr.tobytes(), dtype=torch.uint8).reshape(arr.shape)
    if t.ndim == 2:
        t = t.unsqueeze(-1)
    t = t.permute(2, 0, 1).contiguous().float().div_(255.0)
    return t

_TF.to_tensor = _safe_to_tensor
_TFv2.to_tensor = _safe_to_tensor
try:
    _TFv2.functional.to_tensor = _safe_to_tensor
except Exception:
    pass

from sam3.model_builder import build_sam3_multiplex_video_predictor

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/autodl-tmp/cba_court/frames")
OUT_M = Path(str(ROOT).replace("frames", "masks"))
VIDEO_DIR = Path("/root/autodl-tmp/cba_court/_vdir")
OUT_M.mkdir(parents=True, exist_ok=True)
PT_PATH = "/root/autodl-tmp/sam3_ckpt.pt"
SAM3_DIR = "/root/sam3"
BPE = f"{SAM3_DIR}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
TARGET_W, TARGET_H = 1280, 720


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
    elif masks.shape[1] == len(obj_ids):
        masks = masks.transpose(1, 0, 2)
    for k in range(min(len(masks), len(obj_ids))):
        u = np.logical_or(u, (masks[k] > 0.5).astype(np.uint8)).astype(np.uint8)
    return u


print("loading predictor...", flush=True)
predictor = build_sam3_multiplex_video_predictor(
    checkpoint_path=PT_PATH, bpe_path=BPE, use_fa3=False,
)
print("ready", flush=True)


def run_court(frames_bgr):
    H0, W0 = frames_bgr[0].shape[:2]
    shutil.rmtree(VIDEO_DIR, ignore_errors=True)
    VIDEO_DIR.mkdir(parents=True)
    for i, fr in enumerate(frames_bgr):
        cv2.imwrite(str(VIDEO_DIR / f"{i:05d}.jpg"),
                    cv2.resize(fr, (TARGET_W, TARGET_H)),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    sess = predictor.handle_request(dict(
        type="start_session", resource_path=str(VIDEO_DIR),
        offload_video_to_cpu=True, offload_state_to_cpu=True,
    ))["session_id"]
    predictor.handle_request(dict(type="reset_session", session_id=sess))
    resp = predictor.handle_request(dict(type="add_prompt", session_id=sess,
                                          frame_index=0, text="person"))
    outm = {0: masks_from_out(resp["outputs"])}
    for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sess)):
        outm[r["frame_index"]] = masks_from_out(r["outputs"])
    predictor.handle_request(dict(type="close_session", session_id=sess))
    torch.cuda.empty_cache()
    return [cv2.resize(outm.get(i, np.zeros((TARGET_H, TARGET_W), np.uint8)),
                       (W0, H0), interpolation=cv2.INTER_NEAREST) for i in range(len(frames_bgr))]


courts = {}
for p in sorted(ROOT.rglob("*.jpg")):
    courts.setdefault(p.parent.name, []).append(p)
t0 = time.time()
n_done = 0
for key, files in courts.items():
    files = sorted(files)
    bgrs = [b for b in (cv2.imread(str(f)) for f in files) if b is not None]
    if not bgrs:
        continue
    try:
        masks = run_court(bgrs)
    except Exception as e:
        import traceback
        print(f"ERR court {key}: {e}\n{traceback.format_exc()}", flush=True)
        continue
    (OUT_M / key).mkdir(parents=True, exist_ok=True)
    for f, u in zip(files, masks):
        cv2.imwrite(str(OUT_M / key / (f.stem + "_mask.png")), u * 255)
    n_done += len(files)
    print(f"  {key}: {len(files)}f cov={np.mean([m.mean() for m in masks]):.3f} {time.time()-t0:.1f}s", flush=True)
print(f"DONE courts={len(courts)} frames={n_done} -> {OUT_M}", flush=True)
