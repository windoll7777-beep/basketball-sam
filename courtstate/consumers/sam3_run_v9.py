"""SAM3 v9: chunked propagate, image_size=1008, batch_size=1, num_maskmem=7.
Replaces mangled /root/autodl-tmp/sam3_run.py on remote.
"""
import os, sys, json, time
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import cv2
import numpy as np
import torch
from sam3.model_builder import build_sam3_multiplex_video_predictor

VIDEO = "/root/autodl-tmp/sam3_test_30s.mp4"
OUT = "/root/autodl-tmp/sam3_out"
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{OUT}/referee", exist_ok=True)
os.makedirs(f"{OUT}/red_jersey", exist_ok=True)


def to_array(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def write_records(f, cls, fi, out):
    obj_ids = to_array(out["out_obj_ids"]).reshape(-1)
    probs = to_array(out["out_probs"]).reshape(-1)
    masks = to_array(out["out_binary_masks"])
    if masks.ndim == 3 and masks.shape[0] != len(obj_ids):
        if masks.shape[-1] == len(obj_ids):
            masks = masks.transpose(2, 0, 1)
        else:
            return 0
    n = 0
    for i, oid in enumerate(obj_ids):
        oid = int(oid)
        prob = float(probs[i]) if i < len(probs) else 0.0
        mask = masks[i] if i < len(masks) else None
        if mask is None:
            continue
        arr = (mask > 0.5).astype(np.uint8)
        if arr.sum() == 0:
            continue
        ys, xs = np.where(arr > 0)
        rec = dict(
            frame_idx=int(fi), obj_id=oid, cls=cls,
            cx=float(xs.mean()), cy=float(ys.mean()),
            x1=int(xs.min()), y1=int(ys.min()),
            x2=int(xs.max()), y2=int(ys.max()),
            area=int(arr.sum()),
            score=prob,
        )
        f.write(json.dumps(rec) + "\n")
        n += 1
    f.flush()
    return n


PT_PATH = "/root/autodl-tmp/sam3_ckpt.pt"
if not os.path.exists(PT_PATH):
    from safetensors.torch import load_file
    state = load_file("/root/autodl-tmp/sam3_fp16.safetensors")
    torch.save({"model": state}, PT_PATH)

print("BUILDING PREDICTOR...", flush=True)
t0 = time.time()
predictor = build_sam3_multiplex_video_predictor(
    checkpoint_path=PT_PATH,
    bpe_path="/root/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
    use_fa3=False,
)
print(f"BUILT in {time.time()-t0:.1f}s", flush=True)

cap = cv2.VideoCapture(VIDEO)
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
cap.release()
H, W = frames[0].shape[:2]
print(f"FRAMES {len(frames)} {W}x{H}", flush=True)

video_dir = "/root/autodl-tmp/sam3_test_frames"
import shutil
shutil.rmtree(video_dir, ignore_errors=True)
os.makedirs(video_dir, exist_ok=True)
TARGET_W, TARGET_H = 1280, 720
for i, fr in enumerate(frames):
    small = cv2.resize(fr, (TARGET_W, TARGET_H))
    cv2.imwrite(f"{video_dir}/{i:05d}.jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"WROTE {len(frames)} jpegs @ {TARGET_W}x{TARGET_H}", flush=True)


def run_prompt(prompt_text, out_dir, color):
    """Chunked propagate in 80-frame windows - GC + early-break each chunk."""
    print(f"\n=== PROMPT: {prompt_text} ===", flush=True)
    f_track = open(f"{out_dir}/tracks.jsonl", "w")
    sess = predictor.handle_request(dict(type="start_session", resource_path=video_dir))["session_id"]
    predictor.handle_request(dict(type="reset_session", session_id=sess))

    t0 = time.time()
    resp = predictor.handle_request(dict(type="add_prompt", session_id=sess, frame_index=0, text=prompt_text))
    n0 = write_records(f_track, prompt_text, 0, resp["outputs"])
    print(f"FRAME0 {time.time()-t0:.1f}s, n_masks={n0}", flush=True)

    t1 = time.time()
    n_total = n0
    sample_idx = set(range(0, len(frames), 30)) | {0, len(frames) - 1}
    CHUNK = 80
    start = 0
    while start < len(frames):
        end = min(start + CHUNK, len(frames))
        chunk_stream = predictor.handle_stream_request(
            dict(type="propagate_in_video", session_id=sess, start_frame_idx=start)
        )
        for r in chunk_stream:
            fi = r["frame_index"]
            out = r["outputs"]
            n = write_records(f_track, prompt_text, fi, out)
            n_total += n
            if fi in sample_idx and "out_binary_masks" in out:
                masks = to_array(out["out_binary_masks"])
                obj_ids = to_array(out["out_obj_ids"]).reshape(-1)
                if masks.ndim == 3 and masks.shape[0] != len(obj_ids) and masks.shape[-1] == len(obj_ids):
                    masks = masks.transpose(2, 0, 1)
                overlay = frames[fi].copy()
                for k in range(len(obj_ids)):
                    arr_small = (masks[k] > 0.5).astype(np.uint8)
                    if arr_small.shape != (TARGET_H, TARGET_W):
                        continue
                    arr = cv2.resize(arr_small, (W, H), interpolation=cv2.INTER_NEAREST)
                    overlay[arr > 0] = (overlay[arr > 0] * 0.5 + np.array(color) * 0.5).astype(np.uint8)
                cv2.imwrite(f"{out_dir}/frame_{fi:04d}.jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            if fi >= end - 1:
                break
        torch.cuda.empty_cache()
        print(f"  chunk {start}-{end} done, total_masks={n_total}, vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
        start = end

    print(f"PROPAGATED in {time.time()-t1:.1f}s, total_masks={n_total}", flush=True)
    f_track.close()
    return n_total


n1 = run_prompt("referee", f"{OUT}/referee", [255, 0, 0])
n2 = run_prompt("player in red jersey", f"{OUT}/red_jersey", [0, 0, 255])
print(f"===DONE=== referee={n1} red={n2}", flush=True)