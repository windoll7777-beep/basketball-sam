"""CourtState consumer for SAM3 JSONL tracker output.

Expected record schema (one line per detection):
  {frame_idx:int, obj_id:int, cls:str, cx:float, cy:float,
   x1:int, y1:int, x2:int, y2:int, area:int, score:float}
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class Det:
    frame_idx: int
    obj_id: int
    cls: str
    cx: float
    cy: float
    x1: int
    y1: int
    x2: int
    y2: int
    area: int
    score: float

    @classmethod
    def from_json(cls, s: str) -> "Det":
        d = json.loads(s)
        return cls(
            frame_idx=int(d["frame_idx"]),
            obj_id=int(d["obj_id"]),
            cls=str(d["cls"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            x1=int(d["x1"]),
            y1=int(d["y1"]),
            x2=int(d["x2"]),
            y2=int(d["y2"]),
            area=int(d["area"]),
            score=float(d["score"]),
        )


def load_tracks(path: str | Path) -> list[Det]:
    p = Path(path)
    out: list[Det] = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(Det.from_json(line))
    return out


def by_frame(dets: Iterable[Det]) -> dict[int, list[Det]]:
    bucket: dict[int, list[Det]] = defaultdict(list)
    for d in dets:
        bucket[d.frame_idx].append(d)
    return bucket


def by_track(dets: Iterable[Det]) -> dict[tuple[str, int], list[Det]]:
    bucket: dict[tuple[str, int], list[Det]] = defaultdict(list)
    for d in dets:
        bucket[(d.cls, d.obj_id)].append(d)
    for k in bucket:
        bucket[k].sort(key=lambda x: x.frame_idx)
    return bucket


def track_lifespan(track: list[Det]) -> tuple[int, int, int]:
    if not track:
        return (0, 0, 0)
    frames = [d.frame_idx for d in track]
    return (min(frames), max(frames), len(track))


def filter_class(dets: Iterable[Det], cls: str) -> list[Det]:
    return [d for d in dets if d.cls == cls]