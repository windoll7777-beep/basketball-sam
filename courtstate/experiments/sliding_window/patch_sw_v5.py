"""Sliding-window SAM3 v5: ALL frames write tracks, full-frame video input, more aggresive mem trim."""
import os, sys, glob, time, shutil, json
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2, numpy as np, torch
SAM3_DIR = "/root/sam3"
sys.path.insert(0, SAM3_DIR)
from sam3.model_builder import build_sam3_multiplex_video_predictor

PT = "/root/autodl-tmp/sam3_ckpt.pt"
BPE = SAM3_DIR + "/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
FRAMES = sorted(glob.glob(os.environ.get("SAM3_VIDEO_DIR", "/root/autodl-tmp/test2_full") + "/*.jpg"))
OUT = os.environ.get("SAM3_OUT_DIR", "/root/autodl-tmp/test2_sw5")
os.makedirs(OUT, exist_ok=True)
PROMPT = os.environ.get("SAM3_PROMPTS", "person")
COLOR = tuple(int(x) for x in os.environ.get("SAM3_COLOR", "0,255,0").split(","))

print(f"frames={len(FRAMES)}", flush=True)
print("building predictor...", flush=True)
predictor = build_sam3_multiplex_video_predictor(checkpoint_path=PT, bpe_path=BPE, use_fa3=False)
tr = predictor.model.tracker.model
tr.trim_past_non_cond_mem_for_eval = True
if hasattr(tr, 'num_maskmem') and tr.num_maskmem > 3:
    print(f"reducing num_maskmem {tr.num_maskmem} -> 3", flush=True)
    tr.num_maskmem = 3

VD = "/root/autodl-tmp/_sw5_vdir"
shutil.rmtree(VD, ignore_errors=True); os.makedirs(VD)
for i, f in enumerate(FRAMES):
    cv2.imwrite(f"{VD}/{i:05d}.jpg", cv2.imread(f), [int(cv2.IMWRITE_JPEG_QUALITY), 85])

sess = predictor.handle_request(dict(type="start_session", resource_path=VD,
    offload_video_to_cpu=True, offload_state_to_cpu=True))["session_id"]
predictor.handle_request(dict(type="reset_session", session_id=sess))
predictor.handle_request(dict(type="add_prompt", session_id=sess, frame_index=0, text=PROMPT))

tracks = open(f"{OUT}/tracks.jsonl", "w")
t0 = time.time(); n = 0
for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sess)):
    fi = r.get("frame_index", 0); n += 1
    out = r.get("outputs", {})
    if fi % 30 == 0:
        vram = torch.cuda.memory_allocated()//1024//1024 if torch.cuda.is_available() else 0
        print(f"  f{fi} vram={vram}MB t={time.time()-t0:.0f}s", flush=True)
    masks = np.asarray(out.get("out_binary_masks", [])) if out.get("out_binary_masks") is not None else np.empty(0)
    obj_ids = np.asarray(out.get("out_obj_ids", [])).reshape(-1)
    if masks.ndim == 3 and masks.shape[0] != len(obj_ids) and masks.shape[-1] == len(obj_ids):
        masks = masks.transpose(2, 0, 1)
    if masks.ndim == 3 and masks.shape[0] == len(obj_ids) and len(obj_ids) > 0:
        for k in range(len(obj_ids)):
            m = (masks[k] > 0.5).astype(np.uint8)
            hr, hw = 720, 1280
            if m.shape[:2] != (hr, hw):
                m = cv2.resize(m, (hw, hr), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(m > 0)
            if len(ys) < 50: continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            bw, bh = x2-x1, y2-y1
            if bw*bh < 500 or bw*bh > 0.5*hr*hw or bw < 8 or bh < 15: continue
            tracks.write(json.dumps({
                "frame_idx": fi, "obj_id": int(obj_ids[k]),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": (x1+x2)//2, "cy": (y1+y2)//2,
                "area": int(len(ys)),
            }) + "\n")
predictor.handle_request(dict(type="close_session", session_id=sess))
tracks.close()
print(f"DONE {n} steps -> {OUT}/tracks.jsonl", flush=True)