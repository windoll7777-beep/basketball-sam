"""SAM3 per-frame person mask: one session per frame, close after.
Avoids video-predictor VRAM accumulation. Each frame is independent.
"""
import os, glob, sys, gc, time
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2, numpy as np, torch

SAM3_DIR = "/root/sam3"
sys.path.insert(0, SAM3_DIR)
from sam3.model_builder import build_sam3_multiplex_video_predictor

PT = os.environ.get("SAM3_CKPT_PT", "/root/autodl-tmp/sam3_ckpt.pt")
BPE = SAM3_DIR + "/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
SAFE = os.environ.get("SAM3_CKPT_SAFE", "/root/autodl-tmp/sam3_fp16.safetensors")
FRAMES = sorted(glob.glob(os.environ.get("SAM3_VIDEO_DIR", "/root/autodl-tmp/test2_frames") + "/*.jpg"))
OUT = os.environ.get("SAM3_OUT_DIR", "/root/autodl-tmp/test2_pf")
os.makedirs(OUT, exist_ok=True)
START = int(os.environ.get("SAM3_START", "0"))

print(f"building predictor (one-time load)...", flush=True)
predictor = build_sam3_multiplex_video_predictor(
    checkpoint_path=PT, bpe_path=BPE, use_fa3=False)
print(f"predictor ready. frames={len(FRAMES)} start={START}", flush=True)

def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

for idx in range(START, len(FRAMES)):
    f = FRAMES[idx]
    tag = os.path.basename(f).replace(".jpg", "")
    # one-frame video dir: symlink trick
    tmpv = f"/tmp/pf_{os.getpid()}"
    os.makedirs(tmpv, exist_ok=True)
    cv2.imwrite(f"{tmpv}/{tag}.jpg", cv2.imread(f))
    try:
        sess = predictor.handle_request(dict(
            type="start_session", resource_path=tmpv,
            offload_video_to_cpu=True, offload_state_to_cpu=True))["session_id"]
        predictor.handle_request(dict(type="reset_session", session_id=sess))
        r = predictor.handle_request(dict(
            type="add_prompt", session_id=sess, frame_index=0, text="person"))
        if r.get("mask") is None:
            # stream fallback
            for o in predictor.handle_stream_request(dict(
                type="propagate_in_video", session_id=sess)):
                if o.get("frame_index") == 0 and o.get("outputs") is not None:
                    m = o["outputs"]
                    if isinstance(m, list): m = m[0]
                    m = (m>0.5).astype(np.uint8)*255
                    cv2.imwrite(f"{OUT}/{tag}_mask.png", m)
                break
        else:
            m = r["mask"]
            if isinstance(m, list): m = m[0]
            m = (np.asarray(m)>0.5).astype(np.uint8)*255
            cv2.imwrite(f"{OUT}/{tag}_mask.png", m)
        predictor.handle_request(dict(type="close_session", session_id=sess))
    except Exception as e:
        print(f"  {tag} ERR {e}", flush=True)
    finally:
        import shutil
        shutil.rmtree(tmpv, ignore_errors=True)
        free_vram()
    if idx % 20 == 0:
        allocated = torch.cuda.memory_allocated()//1024//1024 if torch.cuda.is_available() else 0
        print(f"  [{idx+1}/{len(FRAMES)}] {tag} vram={allocated}MB", flush=True)
print(f"DONE -> {OUT}", flush=True)
