"""Sliding-window SAM3: only enable trim_past_non_cond_mem_for_eval.
Avoids the offload trim KeyError bug by leaving offload_output_to_cpu_for_eval=False.
Also monkey-patches _trim_past_out to tolerate missing keys.
"""
import os, sys, glob, time, shutil
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2, numpy as np, torch
SAM3_DIR = "/root/sam3"
sys.path.insert(0, SAM3_DIR)
from sam3.model_builder import build_sam3_multiplex_video_predictor
import sam3.model.video_tracking_multiplex as vtm

PT = "/root/autodl-tmp/sam3_ckpt.pt"
BPE = SAM3_DIR + "/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
FRAMES = sorted(glob.glob(os.environ.get("SAM3_VIDEO_DIR", "/root/autodl-tmp/test2_frames") + "/*.jpg"))
OUT = os.environ.get("SAM3_OUT_DIR", "/root/autodl-tmp/test2_sw2")
os.makedirs(OUT, exist_ok=True)
PROMPT = os.environ.get("SAM3_PROMPTS", "person")
COLOR = tuple(int(x) for x in os.environ.get("SAM3_COLOR", "0,255,0").split(","))

# patch _trim_past_out to tolerate missing keys
def _safe_trim_past_out(past_out, current_out):
    if past_out is None: return None
    out = {}
    for k in ("pred_masks", "obj_ptr", "object_score_logits"):
        if k in past_out:
            out[k] = past_out[k]
    return out
vtm._trim_past_out = _safe_trim_past_out
# also patch the in-module closure
import sam3.model.sam3_multiplex_tracking as smt
if hasattr(smt, "_trim_past_out"):
    smt._trim_past_out = _safe_trim_past_out

print("building predictor...", flush=True)
predictor = build_sam3_multiplex_video_predictor(checkpoint_path=PT, bpe_path=BPE, use_fa3=False)
tr = predictor.model.tracker.model
print(f"BEFORE trim={tr.trim_past_non_cond_mem_for_eval} offload={tr.offload_output_to_cpu_for_eval}")
tr.trim_past_non_cond_mem_for_eval = True   # slide window (this is the key fix)
# offload_output_to_cpu_for_eval left False to avoid the trim KeyError
print(f"AFTER  trim={tr.trim_past_non_cond_mem_for_eval} offload={tr.offload_output_to_cpu_for_eval} num_maskmem={tr.num_maskmem}")

VD = "/root/autodl-tmp/_sw2_vdir"
shutil.rmtree(VD, ignore_errors=True); os.makedirs(VD)
for i, f in enumerate(FRAMES):
    cv2.imwrite(f"{VD}/{i:05d}.jpg", cv2.imread(f), [int(cv2.IMWRITE_JPEG_QUALITY), 85])

sess = predictor.handle_request(dict(type="start_session", resource_path=VD,
    offload_video_to_cpu=True, offload_state_to_cpu=True))["session_id"]
predictor.handle_request(dict(type="reset_session", session_id=sess))
predictor.handle_request(dict(type="add_prompt", session_id=sess, frame_index=0, text=PROMPT))

t0 = time.time(); n = 0
for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sess)):
    fi = r.get("frame_index", 0); n += 1
    if fi % 20 == 0:
        vram = torch.cuda.memory_allocated()//1024//1024 if torch.cuda.is_available() else 0
        print(f"  f{fi} vram={vram}MB t={time.time()-t0:.0f}s", flush=True)
    if fi % 10 == 0 and "out_binary_masks" in r.get("outputs", {}):
        out = r["outputs"]
        masks = np.array(out["out_binary_masks"])
        ids = np.array(out["out_obj_ids"]).reshape(-1)
        frame = cv2.imread(f"{VD}/{fi:05d}.jpg")
        if masks.ndim == 3 and masks.shape[0] == len(ids):
            for k in range(len(ids)):
                m = (masks[k] > 0.5).astype(np.uint8)
                if m.shape == frame.shape[:2]:
                    frame[m > 0] = (frame[m > 0] * 0.5 + np.array(COLOR) * 0.5).astype(np.uint8)
        cv2.imwrite(f"{OUT}/f{fi:05d}.jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
predictor.handle_request(dict(type="close_session", session_id=sess))
print(f"DONE {n} steps -> {OUT}", flush=True)
