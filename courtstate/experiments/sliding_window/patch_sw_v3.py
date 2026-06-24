"""Sliding-window SAM3 v3: track_step writes tracks.jsonl per frame.
Need: bbox + obj_id per object per frame + image_path + frame_idx.
Uses bbox from out_obj_ids + out_bbox_xyxy if present, else from mask centroids.
"""
import os, sys, glob, time, shutil, json
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import cv2, numpy as np, torch
SAM3_DIR = "/root/sam3"
sys.path.insert(0, SAM3_DIR)
from sam3.model_builder import build_sam3_multiplex_video_predictor

PT = "/root/autodl-tmp/sam3_ckpt.pt"
BPE = SAM3_DIR + "/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
FRAMES = sorted(glob.glob(os.environ.get("SAM3_VIDEO_DIR", "/root/autodl-tmp/test2_frames") + "/*.jpg"))
OUT = os.environ.get("SAM3_OUT_DIR", "/root/autodl-tmp/test2_sw3")
os.makedirs(OUT, exist_ok=True)
PROMPT = os.environ.get("SAM3_PROMPTS", "person")
COLOR = tuple(int(x) for x in os.environ.get("SAM3_COLOR", "0,255,0").split(","))

print("building predictor...", flush=True)
predictor = build_sam3_multiplex_video_predictor(checkpoint_path=PT, bpe_path=BPE, use_fa3=False)
tr = predictor.model.tracker.model
print(f"BEFORE trim={tr.trim_past_non_cond_mem_for_eval}")
tr.trim_past_non_cond_mem_for_eval = True
print(f"AFTER  trim={tr.trim_past_non_cond_mem_for_eval} num_maskmem={tr.num_maskmem}")

VD = "/root/autodl-tmp/_sw3_vdir"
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
    if fi % 20 == 0:
        vram = torch.cuda.memory_allocated()//1024//1024 if torch.cuda.is_available() else 0
        print(f"  f{fi} vram={vram}MB t={time.time()-t0:.0f}s", flush=True)
    # extract obj_id + bbox + mask per object per frame
    masks = np.asarray(out.get("out_binary_masks", [])) if out.get("out_binary_masks") is not None else np.empty(0)
    obj_ids = np.asarray(out.get("out_obj_ids", [])).reshape(-1)
    bboxes = out.get("out_bbox_xyxy", None)  # may be tensor or list
    if masks.ndim == 3 and masks.shape[0] != len(obj_ids) and masks.shape[-1] == len(obj_ids):
        masks = masks.transpose(2, 0, 1)
    if fi % 5 == 0 and masks.ndim == 3 and masks.shape[0] == len(obj_ids) and len(obj_ids) > 0:
        # save overlay
        frame = cv2.imread(f"{VD}/{fi:05d}.jpg")
        for k in range(len(obj_ids)):
            m = (masks[k] > 0.5).astype(np.uint8)
            if m.shape != frame.shape[:2]:
                continue
            ys, xs = np.where(m > 0)
            if len(ys) < 20: continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            frame[m > 0] = (frame[m > 0] * 0.5 + np.array(COLOR) * 0.5).astype(np.uint8)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR, 2)
            cv2.putText(frame, f"id{int(obj_ids[k])}", (x1, max(y1-4,12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
            # track row
            tracks.write(json.dumps({
                "frame_idx": fi, "obj_id": int(obj_ids[k]),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": (x1+x2)//2, "cy": (y1+y2)//2,
                "area": int(len(ys)),
            }) + "\n")
        cv2.imwrite(f"{OUT}/f{fi:05d}.jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    elif fi % 5 == 0:
        frame = cv2.imread(f"{VD}/{fi:05d}.jpg")
        cv2.imwrite(f"{OUT}/f{fi:05d}.jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
predictor.handle_request(dict(type="close_session", session_id=sess))
tracks.close()
print(f"DONE {n} steps -> {OUT}/tracks.jsonl", flush=True)
