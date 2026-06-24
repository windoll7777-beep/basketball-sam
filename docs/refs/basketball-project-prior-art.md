# Basketball_Project Prior-Art Notes

Source: https://github.com/Aliayman38/Basketball_Project
Read from: /tmp/refs/Basketball_Project
Date: 2026-06-24

## Pipeline

```text
video
→ detection: YOLOv26n or RT-DETR-L
→ tracking: BoT-SORT / OC-SORT + optional OSNet ReID
→ team classification: CLIP + K-Means++ + HSV fallback + temporal voting
→ analytics: shot, possession, speed, distance
→ court: YOLO-pose keypoints → homography → top-down court
```

## Code lessons to copy

1. Detection wrapper selects RT-DETR if filename contains `rtdetr`; else YOLO.
2. Ball detections do not go into BoT-SORT; ball is tracked/interpolated separately.
3. ID manager caps active IDs: players=10, referees=4, net=2.
4. Team crop uses torso band: y=40%..75% of player bbox, x-margin=10%.
5. CLIP threshold is 0.6; low-confidence team reads fall back to HSV/KMeans.
6. Team assignment uses temporal majority vote and locks after enough stable reads.
7. Court module is independent: keypoints → homography, then tracks centers project to feet.

## What basketball-sam will reuse

- Directory boundaries: detection/tracking/team_clustering/analytics.
- BoT-SORT first, ByteTrack only if dependencies are painful.
- Same `tracks.jsonl` contract already consumed by `courtstate/consumers/sam3_tracker.py`.

## What basketball-sam will not reuse yet

- Flask dashboard.
- Shot detection.
- OCR/jersey number recognition.
- Full CLIP team classification.
