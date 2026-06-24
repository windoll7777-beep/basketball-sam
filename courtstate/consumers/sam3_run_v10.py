"""SAM3 v12: portable, env-driven, error-preserving run script.

Config via env (all optional, defaults shown):
  SAM3_VIDEO            /root/autodl-tmp/sam3_test_30s.mp4
  SAM3_OUT_DIR          /root/autodl-tmp/sam3_out
  SAM3_CKPT_PT          /root/autodl-tmp/sam3_ckpt.pt
  SAM3_CKPT_SAFE        /root/autodl-tmp/sam3_fp16.safetensors
  SAM3_SAM3_DIR         /root/sam3
  SAM3_VIDEO_DIR        /root/autodl-tmp/sam3_test_frames
  SAM3_TARGET_W         1280
  SAM3_TARGET_H         720
  SAM3_SAMPLE_EVERY     30
  SAM3_PROMPTS          referee,player in red jersey
  SAM3_COLORS           referee=255,0,0;player in red jersey=0,0,255
  SAM3_OFFLOAD_VIDEO    1   (set 0 to keep on GPU; requires v7+v8 patches on remote)
  SAM3_OFFLOAD_STATE    1   (set 0 to keep on GPU; reduces VRAM by offloading state)

v12 changes: re-enable offload_state_to_cpu (now accepted by v7+v8 patches). v22 OOM'd
at frame 350/751 because multiplex state grew ~1GB/50 frames; offloading state
keeps VRAM flat. Still uses official single-propagate (no chunking) to avoid
the v10 cascade of asserts that traced to chunked-propagate state divergence.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

# ponytail: env-driven CUDA tuning; honor user override if set
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def env_or(name: str, default: str) -> str:
    return os.environ.get(name, default)


VIDEO = Path(env_or("SAM3_VIDEO", "/root/autodl-tmp/sam3_test_30s.mp4"))
OUT = Path(env_or("SAM3_OUT_DIR", "/root/autodl-tmp/sam3_out"))
PT_PATH = Path(env_or("SAM3_CKPT_PT", "/root/autodl-tmp/sam3_ckpt.pt"))
SAFE_PATH = Path(env_or("SAM3_CKPT_SAFE", "/root/autodl-tmp/sam3_fp16.safetensors"))
SAM3_DIR = Path(env_or("SAM3_SAM3_DIR", "/root/sam3"))
VIDEO_DIR = Path(env_or("SAM3_VIDEO_DIR", "/root/autodl-tmp/sam3_test_frames"))
TARGET_W = int(env_or("SAM3_TARGET_W", "1280"))
TARGET_H = int(env_or("SAM3_TARGET_H", "720"))
SAMPLE_EVERY = int(env_or("SAM3_SAMPLE_EVERY", "30"))
PROMPTS = [p.strip() for p in env_or("SAM3_PROMPTS", "referee,player in red jersey").split(",") if p.strip()]
COLORS_RAW = env_or("SAM3_COLORS", "referee=255,0,0;player in red jersey=0,0,255")
COLORS: dict[str, list[int]] = {}
for kv in COLORS_RAW.split(";"):
    if "=" not in kv:
        continue
    k, v = kv.split("=", 1)
    COLORS[k.strip()] = [int(x) for x in v.split(",")]
OFFLOAD_VIDEO = env_or("SAM3_OFFLOAD_VIDEO", "1") not in ("0", "false", "False")
OFFLOAD_STATE = env_or("SAM3_OFFLOAD_STATE", "1") not in ("0", "false", "False")


def dump_env_debug(path: Path) -> None:
    cfg = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": sys.argv,
        "video": str(VIDEO),
        "out": str(OUT),
        "ckpt_pt": str(PT_PATH),
        "ckpt_safe": str(SAFE_PATH),
        "sam3_dir": str(SAM3_DIR),
        "video_dir": str(VIDEO_DIR),
        "target": [TARGET_W, TARGET_H],
        "prompts": PROMPTS,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        if torch.cuda.is_available() else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2))
    print(f"DEBUG_CFG -> {path}", flush=True)


def dump_error_context(path: Path, exc: BaseException) -> None:
    ctx = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "exc_type": type(exc).__name__,
        "exc_msg": str(exc),
        "traceback": traceback.format_exc(),
        "vram_used_gb": round(torch.cuda.memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "vram_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2) if torch.cuda.is_available() else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ctx, indent=2))
    print(f"ERROR_DUMP -> {path}", flush=True)


def to_array(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def write_records(f, cls, fi, out) -> int:
    obj_ids = to_array(out["out_obj_ids"]).reshape(-1)
    probs = to_array(out["out_probs"]).reshape(-1)
    masks = to_array(out["out_binary_masks"])
    # ponytail: SAM3 multiplex outputs sometimes yield masks with leading-batch axis != obj_ids count.
    # Try to align to (N, H, W) via transpose; if shape is degenerate, skip silently rather than crash.
    if masks.ndim == 3:
        if masks.shape[0] == len(obj_ids):
            pass
        elif masks.shape[-1] == len(obj_ids):
            masks = masks.transpose(2, 0, 1)
        elif masks.shape[1] == len(obj_ids):
            masks = masks.transpose(1, 0, 2)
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


def ensure_ckpt() -> Path:
    if PT_PATH.exists():
        return PT_PATH
    if not SAFE_PATH.exists():
        raise FileNotFoundError(f"no checkpoint: set SAM3_CKPT_PT={PT_PATH} or SAM3_CKPT_SAFE={SAFE_PATH}")
    from safetensors.torch import load_file
    state = load_file(str(SAFE_PATH))
    PT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state}, str(PT_PATH))
    return PT_PATH


def build_predictor():
    sys.path.insert(0, str(SAM3_DIR))
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    bpe = SAM3_DIR / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    return build_sam3_multiplex_video_predictor(
        checkpoint_path=str(PT_PATH),
        bpe_path=str(bpe),
        use_fa3=False,
    )


def write_jpegs(frames: list[np.ndarray]) -> None:
    shutil.rmtree(VIDEO_DIR, ignore_errors=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames):
        small = cv2.resize(fr, (TARGET_W, TARGET_H))
        cv2.imwrite(str(VIDEO_DIR / f"{i:05d}.jpg"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def run_prompt(predictor, prompt_text, out_dir, color, frames, W, H) -> int:
    print(f"\n=== PROMPT: {prompt_text} ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_track = open(out_dir / "tracks.jsonl", "w")
    # ponytail: official pattern — no offload flags, no chunking. v10 cascade of asserts
    # traced to offload_*_to_cpu + start_frame_idx chunked propagate causing mask/state
    # divergence in multiplex hotstart. Official notebook does single propagate from 0.
    sess = predictor.handle_request(dict(
        type="start_session",
        resource_path=str(VIDEO_DIR),
        offload_video_to_cpu=OFFLOAD_VIDEO,
        offload_state_to_cpu=OFFLOAD_STATE,
    ))["session_id"]
    predictor.handle_request(dict(type="reset_session", session_id=sess))

    t0 = time.time()
    resp = predictor.handle_request(dict(type="add_prompt", session_id=sess, frame_index=0, text=prompt_text))
    n0 = write_records(f_track, prompt_text, 0, resp["outputs"])
    print(f"FRAME0 {time.time()-t0:.1f}s, n_masks={n0}", flush=True)

    t1 = time.time()
    n_total = n0
    sample_idx = set(range(0, len(frames), SAMPLE_EVERY)) | {0, len(frames) - 1}
    for r in predictor.handle_stream_request(
        dict(type="propagate_in_video", session_id=sess)
    ):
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
            cv2.imwrite(str(out_dir / f"frame_{fi:04d}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if fi % 50 == 0:
            torch.cuda.empty_cache()
            print(f"  frame {fi} done, total_masks={n_total}, vram={torch.cuda.memory_allocated()/1e9:.2f}GB",
                  flush=True)

    print(f"PROPAGATED in {time.time()-t1:.1f}s, total_masks={n_total}", flush=True)
    f_track.close()
    return n_total


def main() -> int:
    debug_cfg = OUT / "debug_cfg.json"
    error_dump = OUT / "error_dump.json"
    try:
        dump_env_debug(debug_cfg)
        if not VIDEO.exists():
            raise FileNotFoundError(f"video not found: {VIDEO} (set SAM3_VIDEO)")
        OUT.mkdir(parents=True, exist_ok=True)
        ensure_ckpt()
        print("BUILDING PREDICTOR...", flush=True)
        t0 = time.time()
        predictor = build_predictor()
        print(f"BUILT in {time.time()-t0:.1f}s", flush=True)

        cap = cv2.VideoCapture(str(VIDEO))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        H, W = frames[0].shape[:2]
        print(f"FRAMES {len(frames)} {W}x{H}", flush=True)

        write_jpegs(frames)
        print(f"WROTE {len(frames)} jpegs @ {TARGET_W}x{TARGET_H}", flush=True)

        counts = {}
        for p in PROMPTS:
            safe = p.replace(" ", "_").replace("/", "_")
            color = COLORS.get(p, [255, 255, 255])
            counts[p] = run_prompt(predictor, p, OUT / safe, color, frames, W, H)

        print(f"===DONE=== {counts}", flush=True)
        return 0
    except BaseException as exc:
        dump_error_context(error_dump, exc)
        print(f"FATAL: {type(exc).__name__}: {exc}", flush=True)
        raise


if __name__ == "__main__":
    sys.exit(main())