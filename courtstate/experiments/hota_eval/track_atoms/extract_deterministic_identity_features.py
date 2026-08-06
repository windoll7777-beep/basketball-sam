"""Deterministic per-observation identity features from pose keypoints + pixels.

No recognition, no models: keypoint-anchored patches for colours (skin, shoes,
headband, sleeve) and projection-invariant body proportions from keypoint
geometry.  All values are measurements, so they cannot be "misread" the way
VLM answers can.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# COCO keypoint indices
NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHO, R_SHO = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
L_ANK, R_ANK = 15, 16


def _lab_patch(image: np.ndarray, x: float, y: float, radius: int) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, x2 = int(x - radius), int(x + radius + 1)
    y1, y2 = int(y - radius), int(y + radius + 1)
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        return None
    patch = image[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab, axis=0)


def _lab_strip(image: np.ndarray, p1: list[float], p2: list[float], radius: int, n: int = 5) -> np.ndarray | None:
    labs = []
    for t in np.linspace(0.2, 0.8, n):
        x = p1[0] + (p2[0] - p1[0]) * t
        y = p1[1] + (p2[1] - p1[1]) * t
        lab = _lab_patch(image, x, y, radius)
        if lab is not None:
            labs.append(lab)
    if not labs:
        return None
    return np.median(np.stack(labs), axis=0)


def _valid(kp: list[float] | None, image: np.ndarray) -> bool:
    if kp is None or kp[0] is None or kp[1] is None:
        return False
    x, y = kp
    h, w = image.shape[:2]
    return 5 <= x < w - 5 and 5 <= y < h - 5


def extract_observation_features(image: np.ndarray, keypoints: list[list[float]]) -> dict:
    if len(keypoints) != 17:
        raise ValueError("expected 17 keypoints")
    keypoints = [k if k is not None else [None, None] for k in keypoints]
    out: dict[str, object] = {}

    torso = None
    if all(_valid(keypoints[i], image) for i in (L_SHO, R_SHO, L_HIP, R_HIP)):
        torso = float(np.hypot(
            (keypoints[L_SHO][0] + keypoints[R_SHO][0]) / 2 - (keypoints[L_HIP][0] + keypoints[R_HIP][0]) / 2,
            (keypoints[L_SHO][1] + keypoints[R_SHO][1]) / 2 - (keypoints[L_HIP][1] + keypoints[R_HIP][1]) / 2,
        ))
        shoulder_w = float(np.hypot(keypoints[L_SHO][0] - keypoints[R_SHO][0], keypoints[L_SHO][1] - keypoints[R_SHO][1]))
        hip_w = float(np.hypot(keypoints[L_HIP][0] - keypoints[R_HIP][0], keypoints[L_HIP][1] - keypoints[R_HIP][1]))
    else:
        shoulder_w = hip_w = 0.0
    arms = []
    legs = []
    for sho, elb, wri, hip, ank in (
        (L_SHO, L_ELB, L_WRI, L_HIP, L_ANK),
        (R_SHO, R_ELB, R_WRI, R_HIP, R_ANK),
    ):
        if _valid(keypoints[elb], image) and _valid(keypoints[wri], image) and _valid(keypoints[sho], image):
            arms.append(
                float(np.hypot(keypoints[sho][0] - keypoints[elb][0], keypoints[sho][1] - keypoints[elb][1]))
                + float(np.hypot(keypoints[elb][0] - keypoints[wri][0], keypoints[elb][1] - keypoints[wri][1]))
            )
        if _valid(keypoints[hip], image) and _valid(keypoints[ank], image):
            legs.append(float(np.hypot(keypoints[hip][0] - keypoints[ank][0], keypoints[hip][1] - keypoints[ank][1])))
    if torso is not None and torso > 5:
        out["prop_arm_torso"] = (max(arms) / torso) if arms else None
        out["prop_shoulder_torso"] = shoulder_w / torso
        out["prop_hip_shoulder"] = hip_w / max(1.0, shoulder_w)
        out["prop_leg_torso"] = (max(legs) / torso) if legs else None

    skins = []
    if _valid(keypoints[L_ELB], image) and _valid(keypoints[L_WRI], image):
        lab = _lab_strip(image, keypoints[L_ELB], keypoints[L_WRI], 3)
        if lab is not None:
            skins.append(lab)
    if _valid(keypoints[R_ELB], image) and _valid(keypoints[R_WRI], image):
        lab = _lab_strip(image, keypoints[R_ELB], keypoints[R_WRI], 3)
        if lab is not None:
            skins.append(lab)
    if _valid(keypoints[NOSE], image):
        lab = _lab_patch(image, keypoints[NOSE][0], keypoints[NOSE][1], 4)
        if lab is not None:
            skins.append(lab)
    if skins:
        out["skin_lab"] = np.median(np.stack(skins), axis=0).round(1).tolist()

    shoes = []
    for knee_i, ank_i in ((13, L_ANK), (14, R_ANK)):
        if _valid(keypoints[ank_i], image) and _valid(keypoints[knee_i], image):
            ax, ay = keypoints[ank_i]
            kx, ky = keypoints[knee_i]
            fx, fy = ax + (ax - kx) * 0.22, ay + (ay - ky) * 0.22
            if 4 <= fx < image.shape[1] - 4 and 4 <= fy < image.shape[0] - 4:
                lab = _lab_patch(image, fx, fy, 5)
                if lab is not None:
                    shoes.append(lab)
    if shoes:
        out["shoe_lab"] = np.median(np.stack(shoes), axis=0).round(1).tolist()

    for knee_i, name in ((13, "knee_lab_l"), (14, "knee_lab_r")):
        if _valid(keypoints[knee_i], image):
            lab = _lab_patch(image, keypoints[knee_i][0], keypoints[knee_i][1], 5)
            if lab is not None:
                out[name] = lab.round(1).tolist()

    head_pts = [keypoints[i] for i in (NOSE, L_EYE, R_EYE, 3, 4) if _valid(keypoints[i], image)]
    if len(head_pts) >= 3:
        head_arr = np.array(head_pts)
        cx, cy = head_arr.mean(axis=0)
        rw = max(6.0, float(np.abs(head_arr[:, 0] - cx).max()) * 1.6)
        rh = max(8.0, float(np.abs(head_arr[:, 1] - cy).max()) * 2.0)
        band_lab = _lab_patch(image, cx, cy - rh * 0.55, max(3, int(rw * 0.3)))
        face_lab = _lab_patch(image, cx, cy + rh * 0.25, max(3, int(rw * 0.4)))
        if band_lab is not None and face_lab is not None:
            out["headband_delta_lab"] = round(
                float(np.linalg.norm(band_lab.astype(np.float32) - face_lab.astype(np.float32))), 1
            )
        if face_lab is not None:
            out["face_lab"] = face_lab.round(1).tolist()

    sleeves = []
    for sho, elb in ((L_SHO, L_ELB), (R_SHO, R_ELB)):
        if _valid(keypoints[sho], image) and _valid(keypoints[elb], image):
            lab = _lab_strip(image, keypoints[sho], keypoints[elb], 3)
            if lab is not None:
                sleeves.append(lab)
    if sleeves:
        out["upperarm_lab"] = np.median(np.stack(sleeves), axis=0).round(1).tolist()
    return out


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", required=True, type=Path)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.poses.read_text().splitlines() if line.strip()]
    written = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            frame = args.frames_dir / f"f{int(row['frame_idx']):06d}.jpg"
            image = cv2.imread(str(frame))
            if image is None:
                continue
            keypoints = (row.get("pose") or {}).get("keypoints")
            if keypoints is None:
                continue
            feats = extract_observation_features(image, keypoints)
            handle.write(
                json.dumps(
                    {"sample_id": row["sample_id"], "frame_idx": row["frame_idx"], **feats},
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    print(json.dumps({"written": written}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
