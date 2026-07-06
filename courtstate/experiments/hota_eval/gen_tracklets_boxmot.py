"""gen_tracklets_boxmot —— 替代 GTA-Link generate_tracklets.py，直接用 torchreid.models.osnet 手动加载。
输入：MOT txt + img1 帧，输出：tracklets pickle（含 OSNet 特征）。"""
import argparse, os, pickle, glob
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from loguru import logger
from torchreid import models

# 复用 GTA-Link 的 Tracklet 类
import sys
sys.path.insert(0, '/home/d0ng/gta/gta-link')
from Tracklet import Tracklet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='/home/d0ng/gta/gta-link/reid_checkpoints/sports_model.pth.tar-60')
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--tracker', required=True)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 手动构建 OSNet + 加载权重
    model = models.build_model(name='osnet_x1_0', num_classes=616)
    ckpt = torch.load(args.model_path, map_location='cpu', weights_only=False)
    if 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    # 去掉前缀（torchreid 常加 'model.' 前缀）
    new_state = {}
    for k, v in state.items():
        nk = k.replace('module.', '')
        new_state[nk] = v
    model.load_state_dict(new_state, strict=False)
    model.eval().to(device)
    logger.info(f"OSNet loaded on {device}")

    val_transforms = T.Compose([
        T.Resize([256, 128]),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    # 标准 ReID 输入变换（256x128, ImageNet 归一化）
    val_transforms = T.Compose([
        T.Resize([256, 128]),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    split = os.path.basename(args.data_path.rstrip('/'))
    output_dir = os.path.join(os.path.dirname(args.pred_dir), f'{args.tracker}_Tracklets_{split}')
    os.makedirs(output_dir, exist_ok=True)

    seqs = sorted([f for f in os.listdir(args.pred_dir) if f.endswith('.txt')])
    for seq in tqdm(seqs, desc='Seqs'):
        seq = seq.replace('.txt', '')
        imgs = sorted(glob.glob(os.path.join(args.data_path, seq, 'img1', '*')))
        track_res = np.genfromtxt(os.path.join(args.pred_dir, f'{seq}.txt'), dtype=float, delimiter=',')
        if track_res.ndim == 1:
            track_res = track_res.reshape(1, -1)
        logger.info(f"{seq}: {len(track_res)} detections, frames {int(track_res[0][0])}-{int(track_res[-1][0])}")
        last_frame = int(track_res[-1][0])

        seq_tracks = {}
        for frame_id in range(1, last_frame + 1):
            if frame_id % 200 == 0:
                logger.info(f'Processing frame {frame_id}/{last_frame}')
            inds = track_res[:, 0] == frame_id
            frame_res = track_res[inds]
            if len(frame_res) == 0:
                continue
            if frame_id > len(imgs):
                continue
            img = Image.open(imgs[int(frame_id) - 1]).convert('RGB')
            # 当前帧所有检测 crop
            input_batch = []
            bboxes = []
            track_ids_here = []
            for row in frame_res:
                frame, tid, l, t, w, h, score, _, _, _ = row
                l, t, w, h = int(l), int(t), int(w), int(h)
                if w < 5 or h < 10:
                    continue
                crop = img.crop((l, t, l + w, t + h))
                input_batch.append(val_transforms(crop))
                bboxes.append([l, t, l + w, t + h])
                track_ids_here.append(int(tid))
            if not input_batch:
                continue
            batch = torch.stack(input_batch).to(device)
            with torch.no_grad():
                feats = model(batch)
                if feats.dim() > 2:
                    feats = feats.view(feats.size(0), -1)
            feats = feats.cpu().numpy()

            for idx, tid in enumerate(track_ids_here):
                bbox = bboxes[idx]
                feat = feats[idx]
                score = float(frame_res[idx][6])
                if tid not in seq_tracks:
                    seq_tracks[tid] = Tracklet(track_id=tid)
                seq_tracks[tid].append_det(frame_id, score, [bbox[0], bbox[1], bbox[2]-bbox[0], bbox[3]-bbox[1]])
                seq_tracks[tid].append_feat(feat)

        out_file = os.path.join(output_dir, f'{seq}.pkl')
        with open(out_file, 'wb') as f:
            pickle.dump(seq_tracks, f)  # dict {tid: Tracklet}
        logger.info(f'wrote {out_file} {len(seq_tracks)} tracklets')


if __name__ == '__main__':
    main()
